#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define MAX_NB 16
#define MAX_3HOP_OUTER 8
#define MAX_3HOP_INNER 8
#define TWO_PI 6.28318530717958647692

typedef struct {
    int32_t cnt;
    double first_t;
    double last_t;
    double sum_sin24;
    double sum_cos24;
    double sum_sin168;
    double sum_cos168;
    int32_t gap_n;
    double gap_mean;
    double gap_m2;
    double amt_mean;
    double last_amt;
    int32_t repeat_amt_cnt;
    // Small probe ring buffer (last 8 txns: t and amt)
    double rec_t[8];
    double rec_amt[8];
    int32_t rec_head;
    int32_t rec_len;
    // Delayed confirmed labels (only updated when t <= cur_t - label_delay && idx < train_end)
    int32_t del_lab;
    int32_t del_pos;
    // Counterparty ring buffer (last MAX_NB distinct-ish recent neighbors)
    int32_t nb[MAX_NB];
    int32_t nb_head;
    int32_t nb_len;
} AcctState;

static inline void add_nb(AcctState *st, int32_t other) {
    // Avoid immediate duplicate
    int32_t lim = st->nb_len < MAX_NB ? st->nb_len : MAX_NB;
    for (int32_t k = 0; k < lim; ++k) {
        if (st->nb[k] == other) return;
    }
    st->nb[st->nb_head] = other;
    st->nb_head = (st->nb_head + 1) % MAX_NB;
    if (st->nb_len < MAX_NB) st->nb_len++;
}

static inline void update_acct(AcctState *st, double t, double amt, int32_t other) {
    if (st->cnt == 0) {
        st->first_t = t;
    } else {
        double gap = t - st->last_t;
        if (gap >= 0.0) {
            st->gap_n++;
            double delta = gap - st->gap_mean;
            st->gap_mean += delta / (double)st->gap_n;
            st->gap_m2 += delta * (gap - st->gap_mean);
        }
        if (st->last_amt > 0.0 && fabs(amt - st->last_amt) <= 0.10 * st->last_amt) {
            st->repeat_amt_cnt++;
        }
    }
    st->cnt++;
    st->last_t = t;
    st->amt_mean += (amt - st->amt_mean) / (double)st->cnt;
    st->last_amt = amt;

    double ang24 = TWO_PI * fmod(t, 24.0) / 24.0;
    double ang168 = TWO_PI * fmod(t, 168.0) / 168.0;
    st->sum_sin24 += sin(ang24);
    st->sum_cos24 += cos(ang24);
    st->sum_sin168 += sin(ang168);
    st->sum_cos168 += cos(ang168);

    st->rec_t[st->rec_head] = t;
    st->rec_amt[st->rec_head] = amt;
    st->rec_head = (st->rec_head + 1) & 7;
    if (st->rec_len < 8) st->rec_len++;

    if (other >= 0) {
        add_nb(st, other);
    }
}

static inline void extract_ab(
    const AcctState *st,
    double t,
    double amt,
    double prior,
    double smoothing_k,
    double probe_min,
    double probe_max,
    double dormancy_thr,
    float *out_a, // 7 floats
    float *out_b  // 6 floats
) {
    if (st->cnt == 0) {
        out_a[0] = 0.0f; out_a[1] = 0.0f; out_a[2] = 0.0f; out_a[3] = 0.0f;
        out_a[4] = 0.0f; out_a[5] = 0.0f; out_a[6] = 0.0f;
        out_b[0] = 0.0f; out_b[1] = 0.0f; out_b[2] = 0.0f;
        out_b[3] = (float)st->del_pos;
        out_b[4] = (float)st->del_lab;
        out_b[5] = (float)((st->del_pos + smoothing_k * prior) / (st->del_lab + smoothing_k));
        return;
    }
    double inv_c = 1.0 / (double)st->cnt;
    double ms24 = st->sum_sin24 * inv_c, mc24 = st->sum_cos24 * inv_c;
    double r24 = sqrt(ms24 * ms24 + mc24 * mc24);
    double ang24 = TWO_PI * fmod(t, 24.0) / 24.0;
    double align24 = (r24 > 1e-9) ? (sin(ang24) * ms24 + cos(ang24) * mc24) / r24 : 0.0;

    double ms168 = st->sum_sin168 * inv_c, mc168 = st->sum_cos168 * inv_c;
    double r168 = sqrt(ms168 * ms168 + mc168 * mc168);
    double ang168 = TWO_PI * fmod(t, 168.0) / 168.0;
    double align168 = (r168 > 1e-9) ? (sin(ang168) * ms168 + cos(ang168) * mc168) / r168 : 0.0;

    double cur_gap = t - st->last_t;
    double gap_cv = 0.0, gap_z = 0.0;
    if (st->gap_n >= 2 && st->gap_mean > 1e-9) {
        double sd = sqrt(st->gap_m2 / (double)st->gap_n);
        gap_cv = sd / (st->gap_mean + 1e-6);
        gap_z = (cur_gap - st->gap_mean) / (sd + 1e-6);
        if (gap_z > 20.0) gap_z = 20.0;
        if (gap_z < -20.0) gap_z = -20.0;
    }
    double rep_ratio = (double)st->repeat_amt_cnt / (double)st->cnt;

    out_a[0] = (float)align24;
    out_a[1] = (float)r24;
    out_a[2] = (float)align168;
    out_a[3] = (float)r168;
    out_a[4] = (float)gap_cv;
    out_a[5] = (float)gap_z;
    out_a[6] = (float)rep_ratio;

    // Group B
    double age = t - st->first_t;
    double wake = (cur_gap >= dormancy_thr) ? 1.0 : 0.0;
    int32_t probe_cnt = 0;
    for (int32_t k = 0; k < st->rec_len; ++k) {
        double dt = t - st->rec_t[k];
        if (dt >= probe_min && dt <= probe_max) {
            if (amt > 0.0 && st->rec_amt[k] <= 0.25 * amt) {
                probe_cnt++;
            }
        }
    }
    out_b[0] = (float)log1p(age > 0.0 ? age : 0.0);
    out_b[1] = (float)wake;
    out_b[2] = (float)probe_cnt;
    out_b[3] = (float)st->del_pos;
    out_b[4] = (float)st->del_lab;
    out_b[5] = (float)((st->del_pos + smoothing_k * prior) / (st->del_lab + smoothing_k));
}

static inline void extract_c_side(
    const AcctState *states,
    int32_t acct_id,
    double prior,
    double smoothing_k,
    float *out5 // deg2, f2_cnt, f2_rate, f3_cnt, f3_max
) {
    const AcctState *st = &states[acct_id];
    if (st->nb_len == 0) {
        out5[0] = 0.0f;
        out5[1] = 0.0f;
        out5[2] = (float)prior;
        out5[3] = 0.0f;
        out5[4] = (float)prior;
        return;
    }
    int32_t deg2 = 0;
    int32_t f2_pos = 0, f2_lab = 0;
    int32_t f3_pos = 0;
    double f3_max_rate = prior;

    int32_t n1 = st->nb_len;
    for (int32_t k = 0; k < n1; ++k) {
        int32_t w = st->nb[k];
        const AcctState *sw = &states[w];
        deg2 += sw->nb_len;
        f2_pos += sw->del_pos;
        f2_lab += sw->del_lab;

        if (k < MAX_3HOP_OUTER && sw->nb_len > 0) {
            int32_t n2 = sw->nb_len < MAX_3HOP_INNER ? sw->nb_len : MAX_3HOP_INNER;
            for (int32_t j = 0; j < n2; ++j) {
                int32_t z = sw->nb[j];
                if (z == acct_id) continue;
                const AcctState *sz = &states[z];
                f3_pos += sz->del_pos;
                if (sz->del_lab > 0) {
                    double rz = (sz->del_pos + smoothing_k * prior) / (sz->del_lab + smoothing_k);
                    if (rz > f3_max_rate) f3_max_rate = rz;
                }
            }
        }
    }
    out5[0] = (float)log1p((double)deg2);
    out5[1] = (float)f2_pos;
    out5[2] = (float)((f2_pos + smoothing_k * prior) / (f2_lab + smoothing_k));
    out5[3] = (float)log1p((double)f3_pos);
    out5[4] = (float)f3_max_rate;
}

/*
 * Computes 36 strictly causal long-range A/B/C features per row:
 *   [0..6]   src Group A (7)
 *   [7..13]  dst Group A (7)
 *   [14..19] src Group B (6)
 *   [20..25] dst Group B (6)
 *   [26..30] src Group C (5)
 *   [31..35] dst Group C (5)
 * Strictly tie-safe (< t[i]) for all state updates, and strictly
 * (t[j] <= t[i] - label_delay && j < train_end) for all labels.
 */
void compute_lr_abc(
    int64_t n,
    int32_t n_accts,
    const int32_t *src,
    const int32_t *dst,
    const double *t_arr,
    const double *amt_arr,
    const int32_t *y_arr,
    int64_t train_end,
    double label_delay,
    double probe_min,
    double probe_max,
    double dormancy_thr,
    double smoothing_k,
    double init_prior,
    float *out // shape (n, 36)
) {
    AcctState *states = (AcctState *)calloc((size_t)n_accts, sizeof(AcctState));
    if (!states) return;

    int64_t upd_ptr = 0;
    int64_t lbl_ptr = 0;
    double glob_pos = 0.0;
    double glob_lab = 0.0;

    for (int64_t i = 0; i < n; ++i) {
        double ti = t_arr[i];

        // 1. Advance tie-safe state updates strictly < ti
        while (upd_ptr < i && t_arr[upd_ptr] < ti) {
            int32_t su = src[upd_ptr];
            int32_t du = dst[upd_ptr];
            double tu = t_arr[upd_ptr];
            double au = amt_arr[upd_ptr];
            update_acct(&states[su], tu, au, du);
            update_acct(&states[du], tu, au, su);
            upd_ptr++;
        }

        // 2. Advance delayed label resolution strictly <= ti - label_delay && < train_end
        double cut_t = ti - label_delay;
        while (lbl_ptr < train_end && lbl_ptr < i && t_arr[lbl_ptr] <= cut_t) {
            int32_t yv = y_arr[lbl_ptr];
            if (yv >= 0) {
                int32_t sl = src[lbl_ptr];
                int32_t dl = dst[lbl_ptr];
                states[sl].del_lab++;
                states[dl].del_lab++;
                if (yv == 1) {
                    states[sl].del_pos++;
                    states[dl].del_pos++;
                    glob_pos += 1.0;
                }
                glob_lab += 1.0;
            }
            lbl_ptr++;
        }

        double prior = (glob_pos + smoothing_k * init_prior) / (glob_lab + smoothing_k);
        float *row = out + i * 36;
        int32_t si = src[i];
        int32_t di = dst[i];
        double ai = amt_arr[i];

        extract_ab(&states[si], ti, ai, prior, smoothing_k, probe_min, probe_max, dormancy_thr, row + 0, row + 14);
        extract_ab(&states[di], ti, ai, prior, smoothing_k, probe_min, probe_max, dormancy_thr, row + 7, row + 20);
        extract_c_side(states, si, prior, smoothing_k, row + 26);
        extract_c_side(states, di, prior, smoothing_k, row + 31);
    }

    free(states);
}
