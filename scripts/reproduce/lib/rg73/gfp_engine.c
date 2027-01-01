/*
 * Clean-room strictly causal sliding-window Graph Feature Preprocessor (GFP)
 * Inspired by Blanusa et al., ACM ICAIF 2024 (arXiv:2402.08593).
 *
 * Processes chronologically sorted edges in strict timestamp-tie batches:
 *   1. Evict edges with t < t_now - delta.
 *   2. Read 30 strictly past-only pattern & vertex-stat features for all rows at t_now.
 *   3. Insert all rows at t_now into the sliding window.
 *
 * Zero future leakage, zero label access.
 */
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>

#define N_FEATS 30
#define MAX_SCAN 32

typedef struct EdgeNode {
    int32_t nbr;
    int32_t count;
    double last_ts;
    double amt_sum;
    struct EdgeNode *next;
} EdgeNode;

typedef struct {
    int32_t u;
    int32_t v;
    double t;
    double amt;
} QEdge;

typedef struct {
    EdgeNode *head;
    int32_t deg_uniq;
    int32_t edge_cnt;
    double amt_sum;
    double amt_sq_sum;
    double amt_max; /* tracked lazily; exact via scan if needed or running */
} AdjList;

/* Simple pool allocator for EdgeNodes to avoid malloc overhead */
typedef struct PoolBlock {
    EdgeNode *nodes;
    int32_t used;
    int32_t cap;
    struct PoolBlock *next;
} PoolBlock;

typedef struct {
    PoolBlock *head;
    EdgeNode *free_list;
} NodePool;

static EdgeNode *pool_alloc(NodePool *pool) {
    if (pool->free_list) {
        EdgeNode *n = pool->free_list;
        pool->free_list = n->next;
        return n;
    }
    if (!pool->head || pool->head->used >= pool->head->cap) {
        PoolBlock *b = (PoolBlock *)malloc(sizeof(PoolBlock));
        b->cap = 1 << 18;
        b->nodes = (EdgeNode *)malloc((size_t)b->cap * sizeof(EdgeNode));
        b->used = 0;
        b->next = pool->head;
        pool->head = b;
    }
    return &pool->head->nodes[pool->head->used++];
}

static void pool_free_node(NodePool *pool, EdgeNode *n) {
    n->next = pool->free_list;
    pool->free_list = n;
}

static void pool_destroy(NodePool *pool) {
    PoolBlock *b = pool->head;
    while (b) {
        PoolBlock *nx = b->next;
        free(b->nodes);
        free(b);
        b = nx;
    }
    pool->head = NULL;
    pool->free_list = NULL;
}

static void adj_add(AdjList *adj, int32_t nbr, double t, double amt, NodePool *pool) {
    adj->edge_cnt++;
    adj->amt_sum += amt;
    adj->amt_sq_sum += amt * amt;
    if (amt > adj->amt_max) adj->amt_max = amt;

    EdgeNode *cur = adj->head;
    int scanned = 0;
    while (cur && scanned < 64) {
        if (cur->nbr == nbr) {
            cur->count++;
            cur->last_ts = t;
            cur->amt_sum += amt;
            return;
        }
        cur = cur->next;
        scanned++;
    }
    /* Continue full scan if needed so uniqueness is exact */
    while (cur) {
        if (cur->nbr == nbr) {
            cur->count++;
            cur->last_ts = t;
            cur->amt_sum += amt;
            return;
        }
        cur = cur->next;
    }
    EdgeNode *nn = pool_alloc(pool);
    nn->nbr = nbr;
    nn->count = 1;
    nn->last_ts = t;
    nn->amt_sum = amt;
    nn->next = adj->head;
    adj->head = nn;
    adj->deg_uniq++;
}

static void adj_remove(AdjList *adj, int32_t nbr, double amt, NodePool *pool) {
    adj->edge_cnt--;
    adj->amt_sum -= amt;
    adj->amt_sq_sum -= amt * amt;
    if (adj->edge_cnt <= 0) {
        adj->edge_cnt = 0;
        adj->amt_sum = 0.0;
        adj->amt_sq_sum = 0.0;
        adj->amt_max = 0.0;
    } else {
        if (adj->amt_sum < 0.0) adj->amt_sum = 0.0;
        if (adj->amt_sq_sum < 0.0) adj->amt_sq_sum = 0.0;
    }

    EdgeNode **pp = &adj->head;
    while (*pp) {
        if ((*pp)->nbr == nbr) {
            EdgeNode *cur = *pp;
            cur->count--;
            cur->amt_sum -= amt;
            if (cur->amt_sum < 0.0) cur->amt_sum = 0.0;
            if (cur->count <= 0) {
                *pp = cur->next;
                pool_free_node(pool, cur);
                adj->deg_uniq--;
            }
            return;
        }
        pp = &(*pp)->next;
    }
}

static EdgeNode *adj_find(const AdjList *adj, int32_t nbr) {
    EdgeNode *cur = adj->head;
    while (cur) {
        if (cur->nbr == nbr) return cur;
        cur = cur->next;
    }
    return NULL;
}

void compute_gfp_features(
    int64_t n,
    int32_t num_nodes,
    const int32_t *src,
    const int32_t *dst,
    const double *ts,
    const double *amt,
    double delta,
    float *out /* n * N_FEATS */
) {
    AdjList *out_adj = (AdjList *)calloc((size_t)num_nodes, sizeof(AdjList));
    AdjList *in_adj = (AdjList *)calloc((size_t)num_nodes, sizeof(AdjList));
    QEdge *queue = (QEdge *)malloc((size_t)n * sizeof(QEdge));
    NodePool pool = {NULL, NULL};

    /* Reusable scratch mark array for O(1) intersection checks */
    int32_t *mark = (int32_t *)calloc((size_t)num_nodes, sizeof(int32_t));
    int32_t mark_id = 1;

    int64_t q_head = 0, q_tail = 0;
    int64_t i = 0;

    while (i < n) {
        double t_now = ts[i];
        int64_t j = i + 1;
        while (j < n && ts[j] == t_now) j++;

        /* 1. Evict edges strictly older than t_now - delta */
        double cutoff = t_now - delta;
        while (q_head < q_tail && queue[q_head].t < cutoff) {
            QEdge qe = queue[q_head++];
            adj_remove(&out_adj[qe.u], qe.v, qe.amt, &pool);
            adj_remove(&in_adj[qe.v], qe.u, qe.amt, &pool);
        }

        /* 2. Read features for all rows in timestamp-tie batch [i, j) */
        for (int64_t r = i; r < j; r++) {
            int32_t u = src[r];
            int32_t v = dst[r];
            double a = amt[r];
            float *f = out + r * N_FEATS;

            const AdjList *uo = &out_adj[u];
            const AdjList *ui = &in_adj[u];
            const AdjList *vi = &in_adj[v];
            const AdjList *vo = &out_adj[v];

            int32_t u_fo = uo->deg_uniq;
            int32_t u_fi = ui->deg_uniq;
            int32_t v_fi = vi->deg_uniq;
            int32_t v_fo = vo->deg_uniq;

            /* 0..3: windowed fan-out / fan-in */
            f[0] = (float)log1p((double)u_fo);
            f[1] = (float)log1p((double)u_fi);
            f[2] = (float)log1p((double)v_fi);
            f[3] = (float)log1p((double)v_fo);

            /* 4..7: gather-scatter */
            int32_t u_gs = u_fi < u_fo ? u_fi : u_fo;
            int32_t v_gs = v_fi < v_fo ? v_fi : v_fo;
            f[4] = (float)log1p((double)u_gs);
            f[5] = (float)log1p((double)v_gs);
            f[6] = (float)log1p((double)u_fi * (double)u_fo);
            f[7] = (float)log1p((double)v_fi * (double)v_fo);

            /* 8..9: direct pair u->v and 2-cycle v->u */
            EdgeNode *uv = adj_find(uo, v);
            EdgeNode *vu = adj_find(vo, u);
            f[8] = (float)log1p(uv ? (double)uv->count : 0.0);
            f[9] = (float)log1p(uv ? uv->amt_sum : 0.0);
            f[10] = (float)log1p(vu ? (double)vu->count : 0.0);

            /* 11: 3-cycle v -> w -> u (strictly past) */
            int32_t c3 = 0;
            int32_t c4 = 0;
            if (v_fo > 0 && u_fi > 0) {
                if (++mark_id >= 2000000000) {
                    memset(mark, 0, (size_t)num_nodes * sizeof(int32_t));
                    mark_id = 1;
                }
                int32_t m_ui = mark_id;
                int s = 0;
                for (EdgeNode *e = ui->head; e && s < MAX_SCAN; e = e->next, s++) {
                    if (e->nbr != u && e->nbr != v) mark[e->nbr] = m_ui;
                }
                s = 0;
                for (EdgeNode *e = vo->head; e && s < MAX_SCAN; e = e->next, s++) {
                    int32_t w = e->nbr;
                    if (w == u || w == v) continue;
                    if (mark[w] == m_ui) {
                        c3++;
                    }
                    /* 4-cycle: v -> w -> x -> u */
                    int s2 = 0;
                    for (EdgeNode *e2 = out_adj[w].head; e2 && s2 < 8; e2 = e2->next, s2++) {
                        int32_t x = e2->nbr;
                        if (x != u && x != v && x != w && mark[x] == m_ui) {
                            c4++;
                        }
                    }
                }
            }
            f[11] = (float)log1p((double)c3);
            f[12] = (float)log1p((double)c4);

            /* 13: transitive 2-hop u -> w -> v */
            int32_t t2 = 0;
            if (u_fo > 0 && v_fi > 0) {
                if (++mark_id >= 2000000000) {
                    memset(mark, 0, (size_t)num_nodes * sizeof(int32_t));
                    mark_id = 1;
                }
                int32_t m_vi = mark_id;
                int s = 0;
                for (EdgeNode *e = vi->head; e && s < MAX_SCAN; e = e->next, s++) {
                    if (e->nbr != u && e->nbr != v) mark[e->nbr] = m_vi;
                }
                s = 0;
                for (EdgeNode *e = uo->head; e && s < MAX_SCAN; e = e->next, s++) {
                    int32_t w = e->nbr;
                    if (w != u && w != v && mark[w] == m_vi) t2++;
                }
            }
            f[13] = (float)log1p((double)t2);

            /* 14: scatter-gather diamond: exists s -> u and s -> w -> v (w != u) */
            int32_t sg = 0;
            if (u_fi > 0 && v_fi > 0) {
                if (++mark_id >= 2000000000) {
                    memset(mark, 0, (size_t)num_nodes * sizeof(int32_t));
                    mark_id = 1;
                }
                int32_t m_vi = mark_id;
                int s = 0;
                for (EdgeNode *e = vi->head; e && s < MAX_SCAN; e = e->next, s++) {
                    if (e->nbr != u && e->nbr != v) mark[e->nbr] = m_vi;
                }
                s = 0;
                for (EdgeNode *e = ui->head; e && s < 16; e = e->next, s++) {
                    int32_t src_s = e->nbr;
                    if (src_s == u || src_s == v) continue;
                    int s2 = 0;
                    for (EdgeNode *e2 = out_adj[src_s].head; e2 && s2 < 16; e2 = e2->next, s2++) {
                        int32_t w = e2->nbr;
                        if (w != u && w != v && mark[w] == m_vi) sg++;
                    }
                }
            }
            f[14] = (float)log1p((double)sg);

            /* 15..29: windowed vertex statistics for u and v */
            double u_oc = (double)uo->edge_cnt;
            double u_om = u_oc > 0.0 ? uo->amt_sum / u_oc : 0.0;
            double u_ov = u_oc > 1.0 ? (uo->amt_sq_sum / u_oc - u_om * u_om) : 0.0;
            if (u_ov < 0.0) u_ov = 0.0;
            double u_os = sqrt(u_ov);

            double v_ic = (double)vi->edge_cnt;
            double v_im = v_ic > 0.0 ? vi->amt_sum / v_ic : 0.0;
            double v_iv = v_ic > 1.0 ? (vi->amt_sq_sum / v_ic - v_im * v_im) : 0.0;
            if (v_iv < 0.0) v_iv = 0.0;
            double v_is = sqrt(v_iv);

            f[15] = (float)log1p(u_oc);
            f[16] = (float)log1p(uo->amt_sum);
            f[17] = (float)log1p(u_om);
            f[18] = (float)log1p(u_os);
            f[19] = (float)log1p(uo->amt_max);
            f[20] = (float)(u_om > 1e-6 ? log1p(a / u_om) : 0.0);

            f[21] = (float)log1p((double)ui->edge_cnt);
            f[22] = (float)log1p(ui->amt_sum);

            f[23] = (float)log1p(v_ic);
            f[24] = (float)log1p(vi->amt_sum);
            f[25] = (float)log1p(v_im);
            f[26] = (float)log1p(v_is);
            f[27] = (float)(v_im > 1e-6 ? log1p(a / v_im) : 0.0);

            f[28] = (float)log1p((double)vo->edge_cnt);
            f[29] = (float)log1p(vo->amt_sum);
        }

        /* 3. Insert all rows in timestamp-tie batch [i, j) */
        for (int64_t r = i; r < j; r++) {
            int32_t u = src[r];
            int32_t v = dst[r];
            double a = amt[r];
            adj_add(&out_adj[u], v, t_now, a, &pool);
            adj_add(&in_adj[v], u, t_now, a, &pool);
            queue[q_tail].u = u;
            queue[q_tail].v = v;
            queue[q_tail].t = t_now;
            queue[q_tail].amt = a;
            q_tail++;
        }

        i = j;
    }

    free(mark);
    free(queue);
    free(out_adj);
    free(in_adj);
    pool_destroy(&pool);
}
