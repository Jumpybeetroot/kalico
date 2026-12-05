// Kinematic input shapers to minimize motion vibrations in XY plane
//
// Copyright (C) 2019-2020  Kevin O'Connor <kevin@koconnor.net>
// Copyright (C) 2020  Dmitry Butyugin <dmbutyugin@google.com>
//
// This file may be distributed under the terms of the GNU GPLv3 license.

#include <math.h> // sqrt, exp
#include <stddef.h> // offsetof
#include <stdint.h> // uint8_t
#include <stdlib.h> // malloc
#include <string.h> // memset
#include "compiler.h" // __visible
#include "integrate.h" // integrate_weighted
#include "itersolve.h" // struct stepper_kinematics
#include "kin_shaper.h" // struct shaper_pulses
#include "trapq.h" // struct move


/****************************************************************
 * Shaper initialization
 ****************************************************************/

// Shift pulses around 'mid-point' t=0 so that the input shaper is an identity
// transformation for constant-speed motion (i.e. input_shaper(v * T) = v * T)
static void
shift_pulses(struct shaper_pulses *sp)
{
    int i;
    double ts = 0.;
    for (i = 0; i < sp->num_pulses; ++i)
        ts += sp->pulses[i].a * sp->pulses[i].t;
    for (i = 0; i < sp->num_pulses; ++i)
        sp->pulses[i].t -= ts;
}

int
init_shaper(int n, double a[], double t[], struct shaper_pulses *sp)
{
    if (n < 0 || n > ARRAY_SIZE(sp->pulses)) {
        sp->num_pulses = 0;
        return -1;
    }
    int i;
    double sum_a = 0.;
    for (i = 0; i < n; ++i)
        sum_a += a[i];
    double inv_a = 1. / sum_a;
    // Reverse pulses vs their traditional definition
    for (i = 0; i < n; ++i) {
        sp->pulses[n-i-1].a = a[i] * inv_a;
        sp->pulses[n-i-1].t = -t[i];
    }
    sp->num_pulses = n;
    shift_pulses(sp);
    return 0;
}


/****************************************************************
 * Generic position calculation via shaper convolution
 ****************************************************************/

static inline double
get_axis_position(const struct move *m, int axis, double move_time)
{
    double axis_r = m->axes_r.axis[axis - 'x'];
    double start_pos = m->start_pos.axis[axis - 'x'];
    double move_dist = move_get_distance(m, move_time);
    return start_pos + axis_r * move_dist;
}

static inline double
get_axis_position_across_moves(const struct move *m, int axis, double time)
{
    while (likely(time < 0.)) {
        m = list_prev_entry(m, node);
        time += m->move_t;
    }
    while (likely(time > m->move_t)) {
        time -= m->move_t;
        m = list_next_entry(m, node);
    }
    return get_axis_position(m, axis, time);
}

// Calculate the position from the convolution of the shaper with input signal
inline double
shaper_calc_position(const struct move *m, int axis, double move_time
                     , const struct shaper_pulses *sp)
{
    double res = 0.;
    int num_pulses = sp->num_pulses, i;
    for (i = 0; i < num_pulses; ++i) {
        double t = sp->pulses[i].t, a = sp->pulses[i].a;
        res += a * get_axis_position_across_moves(m, axis, move_time + t);
    }
    return res;
}

/****************************************************************
 * Generic position calculation via smoother integration
 ****************************************************************/

// Calculate the definitive integral over a range of moves
static double
range_integrate(const struct move *m, int axis, double move_time
                , const struct smoother *sm)
{
    move_time += sm->t_offs;
    while (unlikely(move_time < 0.)) {
        m = list_prev_entry(m, node);
        move_time += m->move_t;
    }
    while (unlikely(move_time > m->move_t)) {
        move_time -= m->move_t;
        m = list_next_entry(m, node);
    }
    // Calculate integral for the current move
    double start = move_time - sm->hst, end = move_time + sm->hst;
    double t0 = move_time;
    if (unlikely(start >= 0. && end <= m->move_t))
        return integrate_move(m, axis, m->start_pos.axis[axis - 'x'],
                              t0, &sm->pm_diff);
    smoother_antiderivatives left =
        likely(start < 0.) ? calc_antiderivatives(sm, t0) : sm->p_hst;
    smoother_antiderivatives right =
        likely(end > m->move_t) ? calc_antiderivatives(sm, t0 - m->move_t)
                                : sm->m_hst;
    smoother_antiderivatives diff = diff_antiderivatives(&right, &left);
    double res = integrate_move(m, axis, m->start_pos.axis[axis - 'x'],
                                t0, &diff);
    // Integrate over previous moves
    const struct move *prev = m;
    while (likely(start < 0.)) {
        prev = list_prev_entry(prev, node);
        start += prev->move_t;
        t0 += prev->move_t;
        smoother_antiderivatives r = left;
        left = likely(start < 0.) ? calc_antiderivatives(sm, t0)
                                  : sm->p_hst;
        diff = diff_antiderivatives(&r, &left);
        res += integrate_move(prev, axis, prev->start_pos.axis[axis - 'x'],
                              t0, &diff);
    }
    // Integrate over future moves
    t0 = move_time;
    while (likely(end > m->move_t)) {
        end -= m->move_t;
        t0 -= m->move_t;
        m = list_next_entry(m, node);
        smoother_antiderivatives l = right;
        right = likely(end > m->move_t) ? calc_antiderivatives(sm,
                                                               t0 - m->move_t)
                                        : sm->m_hst;
        diff = diff_antiderivatives(&right, &l);
        res += integrate_move(m, axis, m->start_pos.axis[axis - 'x'],
                              t0, &diff);
    }
    return res;
}

// Calculate average position using the specified smoother
static inline double
smoother_calc_position(const struct move *m, int axis, double move_time
                       , const struct smoother *sm)
{
    return range_integrate(m, axis, move_time, sm);
}

/****************************************************************
 * Kinematics-related shaper code
 ****************************************************************/

#define DUMMY_T 500.0
#define STRETCH_MAP_MAX 8
#define SHAPER_SCHED_MAX 32

// Belt-stretch term that follows a belt-frequency map. A smoother that puts
// the belt stretch back (smooth_flatness) holds the term "acceleration /
// omega^2" for one belt frequency. The stretch kernel st_x / st_y is that
// term on its own, and the map holds, per bed position, by how much more (or
// less) of it the local belt frequency needs: gain = (f_ref / f_local)^2 - 1.
struct stretch_map {
    int nx, ny;
    uint8_t has_cross;
    double xs[STRETCH_MAP_MAX], ys[STRETCH_MAP_MAX];
    double gain_x[STRETCH_MAP_MAX * STRETCH_MAP_MAX];
    double gain_y[STRETCH_MAP_MAX * STRETCH_MAP_MAX];
    double cross_xy[STRETCH_MAP_MAX * STRETCH_MAP_MAX];
};

// One complete axis shaping configuration (discrete shaper or polynomial
// smoother + optional map-scaled belt-stretch kernel).
struct shaper_axis_cfg {
    struct shaper_pulses sp;
    struct smoother sm;
    struct smoother st;
};

// Time-scheduled axis shaper transition blended over [start_time, end_time]
// using a C^2 quintic smoothstep (6u^5 - 15u^4 + 10u^3).
struct shaper_transition {
    struct shaper_axis_cfg cfg;
    double start_time;
    double end_time;
    double inv_blend;
};

struct shaper_schedule {
    int count;
    struct shaper_transition entries[SHAPER_SCHED_MAX];
};

struct input_shaper {
    struct stepper_kinematics sk;
    struct stepper_kinematics *orig_sk;
    struct move m;
    struct shaper_pulses sp_x, sp_y;
    struct smoother sm_x, sm_y;
    struct smoother st_x, st_y;
    struct stretch_map smap;
    struct shaper_schedule sched_x, sched_y;
    double min_pre_active, min_post_active;
};

// Index of the grid cell holding v and the position inside it (0..1),
// clamped to the grid
static inline int
stretch_map_cell(const double *pts, int n, double v, double *frac)
{
    if (n < 2 || v <= pts[0]) {
        *frac = 0.;
        return 0;
    }
    if (v >= pts[n-1]) {
        *frac = 1.;
        return n - 2;
    }
    int i = 0;
    while (i < n - 2 && v >= pts[i+1])
        ++i;
    *frac = (v - pts[i]) / (pts[i+1] - pts[i]);
    return i;
}

// Bilinear lookup of a gain grid (row-major, rows along y)
static double
stretch_map_lookup(const struct stretch_map *sm, const double *grid
                   , double x, double y)
{
    double fx, fy;
    int ix = stretch_map_cell(sm->xs, sm->nx, x, &fx);
    int iy = stretch_map_cell(sm->ys, sm->ny, y, &fy);
    int ix1 = sm->nx > 1 ? ix + 1 : ix, iy1 = sm->ny > 1 ? iy + 1 : iy;
    double g00 = grid[iy * sm->nx + ix], g10 = grid[iy * sm->nx + ix1];
    double g01 = grid[iy1 * sm->nx + ix], g11 = grid[iy1 * sm->nx + ix1];
    double g0 = g00 + (g10 - g00) * fx, g1 = g01 + (g11 - g01) * fx;
    return g0 + (g1 - g0) * fy;
}

// The extra belt stretch an axis needs at toolhead position (x, y)
static inline double
stretch_term(const struct input_shaper *is, const struct move *m, int axis
             , double move_time, double x, double y)
{
    const struct smoother *st = axis == 'x' ? &is->st_x : &is->st_y;
    const double *grid = axis == 'x' ? is->smap.gain_x : is->smap.gain_y;
    double gain = stretch_map_lookup(&is->smap, grid, x, y);
    if (!gain)
        return 0.;
    return gain * smoother_calc_position(m, axis, move_time, st);
}

// Evaluate one axis configuration (shaper or smoother + optional stretch map).
// If st_tot_out is non-NULL, stores the full local diagonal belt-stretch term
// (1 + gain) * st(t) so CoreXY mode-space cross-coupling can apply sigma * st_tot
// onto the orthogonal axis without re-integrating the stretch kernel.
static double
eval_axis_cfg_ex(const struct input_shaper *is, const struct shaper_axis_cfg *cfg
                 , const struct move *m, int axis, double move_time
                 , double other_coord, double *st_tot_out)
{
    double pos;
    double st_tot = 0.;
    if (cfg->sp.num_pulses)
        pos = shaper_calc_position(m, axis, move_time, &cfg->sp);
    else if (cfg->sm.hst)
        pos = smoother_calc_position(m, axis, move_time, &cfg->sm);
    else
        pos = get_axis_position(m, axis, move_time);
    if (unlikely(cfg->st.hst && is->smap.nx)) {
        double sx = axis == 'x' ? pos : other_coord;
        double sy = axis == 'y' ? pos : other_coord;
        const double *grid = axis == 'x' ? is->smap.gain_x : is->smap.gain_y;
        double gain = stretch_map_lookup(&is->smap, grid, sx, sy);
        if (gain || st_tot_out) {
            double st_val = smoother_calc_position(m, axis, move_time, &cfg->st);
            if (gain)
                pos += gain * st_val;
            st_tot = (1.0 + gain) * st_val;
        }
    }
    if (st_tot_out)
        *st_tot_out = st_tot;
    return pos;
}

// Evaluate a time-scheduled axis with C^2 quintic smoothstep crossfading
static double
eval_axis_scheduled_ex(const struct input_shaper *is
                       , const struct shaper_schedule *sched
                       , const struct move *m, int axis, double move_time
                       , double other_coord, double *st_tot_out)
{
    double t = m->print_time + move_time;
    int i = sched->count - 1;
    while (i > 0 && t < sched->entries[i].start_time)
        --i;
    const struct shaper_transition *tr = &sched->entries[i];
    if (i == 0 || !tr->inv_blend || t >= tr->end_time)
        return eval_axis_cfg_ex(is, &tr->cfg, m, axis, move_time
                                , other_coord, st_tot_out);
    double u = (t - tr->start_time) * tr->inv_blend;
    if (u < 0.) u = 0.;
    else if (u > 1.) u = 1.;
    double u3 = u * u * u;
    double lam = u3 * (10.0 + u * (-15.0 + 6.0 * u));
    double st0 = 0., st1 = 0.;
    double p0 = eval_axis_cfg_ex(is, &sched->entries[i - 1].cfg, m, axis
                                 , move_time, other_coord
                                 , st_tot_out ? &st0 : NULL);
    double p1 = eval_axis_cfg_ex(is, &tr->cfg, m, axis, move_time
                                 , other_coord, st_tot_out ? &st1 : NULL);
    if (st_tot_out)
        *st_tot_out = st0 + lam * (st1 - st0);
    return p0 + lam * (p1 - p0);
}

static inline double
eval_axis_scheduled(const struct input_shaper *is
                    , const struct shaper_schedule *sched
                    , const struct move *m, int axis, double move_time
                    , double other_coord)
{
    return eval_axis_scheduled_ex(is, sched, m, axis, move_time
                                  , other_coord, NULL);
}

// Optimized calc_position when only x axis is needed
static double
shaper_x_calc_position(struct stepper_kinematics *sk, struct move *m
                       , double move_time)
{
    struct input_shaper *is = container_of(sk, struct input_shaper, sk);
    if (unlikely(is->sched_x.count)) {
        double y_coord = is->smap.nx ? move_get_coord(m, move_time).y : 0.;
        is->m.start_pos.x = eval_axis_scheduled(
            is, &is->sched_x, m, 'x', move_time, y_coord);
        return is->orig_sk->calc_position_cb(is->orig_sk, &is->m, DUMMY_T);
    }
    if (!is->sp_x.num_pulses && !is->sm_x.hst)
        return is->orig_sk->calc_position_cb(is->orig_sk, m, move_time);
    is->m.start_pos.x = is->sp_x.num_pulses
        ?   shaper_calc_position(m, 'x', move_time, &is->sp_x)
        : smoother_calc_position(m, 'x', move_time, &is->sm_x);
    if (unlikely(is->st_x.hst && is->smap.nx))
        is->m.start_pos.x += stretch_term(
            is, m, 'x', move_time, is->m.start_pos.x
            , move_get_coord(m, move_time).y);
    return is->orig_sk->calc_position_cb(is->orig_sk, &is->m, DUMMY_T);
}

// Optimized calc_position when only y axis is needed
static double
shaper_y_calc_position(struct stepper_kinematics *sk, struct move *m
                       , double move_time)
{
    struct input_shaper *is = container_of(sk, struct input_shaper, sk);
    if (unlikely(is->sched_y.count)) {
        double x_coord = is->smap.nx ? move_get_coord(m, move_time).x : 0.;
        is->m.start_pos.y = eval_axis_scheduled(
            is, &is->sched_y, m, 'y', move_time, x_coord);
        return is->orig_sk->calc_position_cb(is->orig_sk, &is->m, DUMMY_T);
    }
    if (!is->sp_y.num_pulses && !is->sm_y.hst)
        return is->orig_sk->calc_position_cb(is->orig_sk, m, move_time);
    is->m.start_pos.y = is->sp_y.num_pulses
        ?   shaper_calc_position(m, 'y', move_time, &is->sp_y)
        : smoother_calc_position(m, 'y', move_time, &is->sm_y);
    if (unlikely(is->st_y.hst && is->smap.nx))
        is->m.start_pos.y += stretch_term(
            is, m, 'y', move_time, move_get_coord(m, move_time).x
            , is->m.start_pos.y);
    return is->orig_sk->calc_position_cb(is->orig_sk, &is->m, DUMMY_T);
}

// General calc_position for both x and y axes
static double
shaper_xy_calc_position(struct stepper_kinematics *sk, struct move *m
                        , double move_time)
{
    struct input_shaper *is = container_of(sk, struct input_shaper, sk);
    if (unlikely(is->sched_x.count || is->sched_y.count)) {
        struct coord raw = move_get_coord(m, move_time);
        is->m.start_pos = raw;
        double st_x_tot = 0., st_y_tot = 0.;
        uint8_t want_cross = is->smap.nx && is->smap.has_cross;
        if (is->sched_x.count) {
            is->m.start_pos.x = eval_axis_scheduled_ex(
                is, &is->sched_x, m, 'x', move_time, raw.y
                , want_cross ? &st_x_tot : NULL);
        } else if (is->sp_x.num_pulses || is->sm_x.hst) {
            is->m.start_pos.x = is->sp_x.num_pulses
                ? shaper_calc_position(m, 'x', move_time, &is->sp_x)
                : smoother_calc_position(m, 'x', move_time, &is->sm_x);
            if (unlikely(is->st_x.hst && is->smap.nx)) {
                double gx = stretch_map_lookup(
                    &is->smap, is->smap.gain_x, is->m.start_pos.x, raw.y);
                if (gx || want_cross) {
                    double st_val = smoother_calc_position(
                        m, 'x', move_time, &is->st_x);
                    if (gx)
                        is->m.start_pos.x += gx * st_val;
                    st_x_tot = (1.0 + gx) * st_val;
                }
            }
        }
        if (is->sched_y.count) {
            is->m.start_pos.y = eval_axis_scheduled_ex(
                is, &is->sched_y, m, 'y', move_time, is->m.start_pos.x
                , want_cross ? &st_y_tot : NULL);
        } else if (is->sp_y.num_pulses || is->sm_y.hst) {
            is->m.start_pos.y = is->sp_y.num_pulses
                ? shaper_calc_position(m, 'y', move_time, &is->sp_y)
                : smoother_calc_position(m, 'y', move_time, &is->sm_y);
            if (unlikely(is->st_y.hst && is->smap.nx)) {
                double gy = stretch_map_lookup(
                    &is->smap, is->smap.gain_y, is->m.start_pos.x
                    , is->m.start_pos.y);
                if (gy || want_cross) {
                    double st_val = smoother_calc_position(
                        m, 'y', move_time, &is->st_y);
                    if (gy)
                        is->m.start_pos.y += gy * st_val;
                    st_y_tot = (1.0 + gy) * st_val;
                }
            }
        }
        if (unlikely(want_cross && (st_x_tot != 0. || st_y_tot != 0.))) {
            double sigma = stretch_map_lookup(
                &is->smap, is->smap.cross_xy
                , is->m.start_pos.x, is->m.start_pos.y);
            if (sigma) {
                is->m.start_pos.x += sigma * st_y_tot;
                is->m.start_pos.y += sigma * st_x_tot;
            }
        }
        return is->orig_sk->calc_position_cb(is->orig_sk, &is->m, DUMMY_T);
    }
    if (!is->sp_x.num_pulses && !is->sp_y.num_pulses
            && !is->sm_x.hst && !is->sm_y.hst)
        return is->orig_sk->calc_position_cb(is->orig_sk, m, move_time);
    is->m.start_pos = move_get_coord(m, move_time);
    if (is->sp_x.num_pulses || is->sm_x.hst)
        is->m.start_pos.x = is->sp_x.num_pulses
            ?   shaper_calc_position(m, 'x', move_time, &is->sp_x)
            : smoother_calc_position(m, 'x', move_time, &is->sm_x);
    if (is->sp_y.num_pulses || is->sm_y.hst)
        is->m.start_pos.y = is->sp_y.num_pulses
            ?   shaper_calc_position(m, 'y', move_time, &is->sp_y)
            : smoother_calc_position(m, 'y', move_time, &is->sm_y);
    if (unlikely(is->smap.nx && (is->st_x.hst || is->st_y.hst))) {
        // Both stretch terms are looked up at the same (smoothed) position
        double x = is->m.start_pos.x, y = is->m.start_pos.y;
        if (unlikely(is->smap.has_cross)) {
            double sigma = stretch_map_lookup(&is->smap, is->smap.cross_xy, x, y);
            if (is->st_x.hst) {
                double gx = stretch_map_lookup(&is->smap, is->smap.gain_x, x, y);
                if (gx || sigma) {
                    double st_x_val = smoother_calc_position(
                        m, 'x', move_time, &is->st_x);
                    if (gx)
                        is->m.start_pos.x += gx * st_x_val;
                    if (sigma)
                        is->m.start_pos.y += sigma * (1.0 + gx) * st_x_val;
                }
            }
            if (is->st_y.hst) {
                double gy = stretch_map_lookup(&is->smap, is->smap.gain_y, x, y);
                if (gy || sigma) {
                    double st_y_val = smoother_calc_position(
                        m, 'y', move_time, &is->st_y);
                    if (gy)
                        is->m.start_pos.y += gy * st_y_val;
                    if (sigma)
                        is->m.start_pos.x += sigma * (1.0 + gy) * st_y_val;
                }
            }
        } else {
            if (is->st_x.hst)
                is->m.start_pos.x += stretch_term(is, m, 'x', move_time, x, y);
            if (is->st_y.hst)
                is->m.start_pos.y += stretch_term(is, m, 'y', move_time, x, y);
        }
    }
    return is->orig_sk->calc_position_cb(is->orig_sk, &is->m, DUMMY_T);
}

// A callback that forwards post_cb call to the original kinematics
static void
shaper_commanded_pos_post_fixup(struct stepper_kinematics *sk)
{
    struct input_shaper *is = container_of(sk, struct input_shaper, sk);
    is->orig_sk->commanded_pos = sk->commanded_pos;
    is->orig_sk->post_cb(is->orig_sk);
    sk->commanded_pos = is->orig_sk->commanded_pos;
}

static void
cfg_scan_window(const struct shaper_pulses *sp, const struct smoother *sm
                , double *pre_out, double *post_out)
{
    double pre = 0., post = 0.;
    if (sp->num_pulses) {
        pre = sp->pulses[sp->num_pulses - 1].t;
        post = -sp->pulses[0].t;
    } else if (sm->hst) {
        pre = sm->hst + sm->t_offs;
        post = sm->hst - sm->t_offs;
    }
    if (pre < 0.) pre = 0.;
    if (post < 0.) post = 0.;
    *pre_out = pre;
    *post_out = post;
}

static void
shaper_note_generation_time(struct input_shaper *is)
{
    double pre_active = is->min_pre_active;
    double post_active = is->min_post_active;
    double pre = 0., post = 0.;
    if (is->sk.active_flags & AF_X) {
        if (is->sched_x.count) {
            int i;
            for (i = 0; i < is->sched_x.count; ++i) {
                cfg_scan_window(&is->sched_x.entries[i].cfg.sp
                                , &is->sched_x.entries[i].cfg.sm, &pre, &post);
                if (pre > pre_active) pre_active = pre;
                if (post > post_active) post_active = post;
            }
        } else {
            cfg_scan_window(&is->sp_x, &is->sm_x, &pre, &post);
            if (pre > pre_active) pre_active = pre;
            if (post > post_active) post_active = post;
        }
    }
    if (is->sk.active_flags & AF_Y) {
        if (is->sched_y.count) {
            int i;
            for (i = 0; i < is->sched_y.count; ++i) {
                cfg_scan_window(&is->sched_y.entries[i].cfg.sp
                                , &is->sched_y.entries[i].cfg.sm, &pre, &post);
                if (pre > pre_active) pre_active = pre;
                if (post > post_active) post_active = post;
            }
        } else {
            cfg_scan_window(&is->sp_y, &is->sm_y, &pre, &post);
            if (pre > pre_active) pre_active = pre;
            if (post > post_active) post_active = post;
        }
    }
    is->sk.gen_steps_pre_active = pre_active;
    is->sk.gen_steps_post_active = post_active;
}

void __visible
input_shaper_update_sk(struct stepper_kinematics *sk)
{
    struct input_shaper *is = container_of(sk, struct input_shaper, sk);
    if ((is->orig_sk->active_flags & (AF_X | AF_Y)) == (AF_X | AF_Y))
        is->sk.calc_position_cb = shaper_xy_calc_position;
    else if (is->orig_sk->active_flags & AF_X)
        is->sk.calc_position_cb = shaper_x_calc_position;
    else if (is->orig_sk->active_flags & AF_Y)
        is->sk.calc_position_cb = shaper_y_calc_position;
    is->sk.active_flags = is->orig_sk->active_flags;
    shaper_note_generation_time(is);
}

int __visible
input_shaper_set_sk(struct stepper_kinematics *sk
                    , struct stepper_kinematics *orig_sk)
{
    struct input_shaper *is = container_of(sk, struct input_shaper, sk);
    if (orig_sk->active_flags == AF_X)
        is->sk.calc_position_cb = shaper_x_calc_position;
    else if (orig_sk->active_flags == AF_Y)
        is->sk.calc_position_cb = shaper_y_calc_position;
    else if (orig_sk->active_flags & (AF_X | AF_Y))
        is->sk.calc_position_cb = shaper_xy_calc_position;
    else
        return -1;
    is->sk.active_flags = orig_sk->active_flags;
    is->orig_sk = orig_sk;
    is->sk.commanded_pos = orig_sk->commanded_pos;
    is->sk.last_flush_time = orig_sk->last_flush_time;
    is->sk.last_move_time = orig_sk->last_move_time;
    if (orig_sk->post_cb) {
        is->sk.post_cb = shaper_commanded_pos_post_fixup;
    }
    return 0;
}

int __visible
input_shaper_set_shaper_params(struct stepper_kinematics *sk, char axis
                               , int n, double a[], double t[])
{
    if (axis != 'x' && axis != 'y')
        return -1;
    struct input_shaper *is = container_of(sk, struct input_shaper, sk);
    struct shaper_pulses *sp = axis == 'x' ? &is->sp_x : &is->sp_y;
    struct smoother *sm = axis == 'x' ? &is->sm_x : &is->sm_y;
    int status = 0;
    // Ignore input shaper update if the axis is not active
    if (is->orig_sk->active_flags & (axis == 'x' ? AF_X : AF_Y)) {
        status = init_shaper(n, a, t, sp);
        memset(sm, 0, sizeof(*sm));
        // A stretch kernel belongs to the smoother it was set after
        memset(axis == 'x' ? &is->st_x : &is->st_y, 0, sizeof(is->st_x));
        if (axis == 'x')
            is->sched_x.count = 0;
        else
            is->sched_y.count = 0;
        shaper_note_generation_time(is);
    }
    return status;
}

int __visible
input_shaper_set_smoother_params(struct stepper_kinematics *sk, char axis
                                 , int n, double a[], double t_sm)
{
    if (axis != 'x' && axis != 'y')
        return -1;
    struct input_shaper *is = container_of(sk, struct input_shaper, sk);
    struct shaper_pulses *sp = axis == 'x' ? &is->sp_x : &is->sp_y;
    struct smoother *sm = axis == 'x' ? &is->sm_x : &is->sm_y;
    int status = 0;
    if (is->orig_sk->active_flags & (axis == 'x' ? AF_X : AF_Y)) {
        status = init_smoother(n, a, t_sm, sm);
        sp->num_pulses = 0;
        // A stretch kernel belongs to the smoother it was set after
        memset(axis == 'x' ? &is->st_x : &is->st_y, 0, sizeof(is->st_x));
        if (axis == 'x')
            is->sched_x.count = 0;
        else
            is->sched_y.count = 0;
        shaper_note_generation_time(is);
    }
    return status;
}

// Reserve a minimum step-generation scan window so zero-stop scheduled
// crossfades between narrower and wider shapers never require a flush.
void __visible
input_shaper_set_min_scan_window(struct stepper_kinematics *sk
                                 , double min_pre, double min_post)
{
    struct input_shaper *is = container_of(sk, struct input_shaper, sk);
    is->min_pre_active = min_pre > 0. ? min_pre : 0.;
    is->min_post_active = min_post > 0. ? min_post : 0.;
    shaper_note_generation_time(is);
}

// Prune completed transitions strictly older than last_flush_time - post_active
static void
shaper_schedule_prune(struct input_shaper *is, struct shaper_schedule *sched)
{
    if (sched->count <= 1)
        return;
    double cleanup_time = is->sk.last_flush_time - is->sk.gen_steps_post_active;
    int drop = 0;
    while (drop + 1 < sched->count
           && sched->entries[drop + 1].end_time <= cleanup_time)
        ++drop;
    if (drop > 0) {
        int remain = sched->count - drop;
        memmove(&sched->entries[0], &sched->entries[drop]
                , remain * sizeof(sched->entries[0]));
        sched->count = remain;
    }
}

// Return how many schedule transition slots remain free on an axis after
// pruning completed entries older than last_flush_time - post_active.
int __visible
input_shaper_schedule_slots_free(struct stepper_kinematics *sk, char axis)
{
    if (axis != 'x' && axis != 'y')
        return -1;
    struct input_shaper *is = container_of(sk, struct input_shaper, sk);
    if (!(is->orig_sk->active_flags & (axis == 'x' ? AF_X : AF_Y)))
        return SHAPER_SCHED_MAX;
    struct shaper_schedule *sched = axis == 'x' ? &is->sched_x : &is->sched_y;
    shaper_schedule_prune(is, sched);
    // Reserve 1 slot for the implicit base entry when sched->count == 0
    int used = sched->count ? sched->count : 1;
    return SHAPER_SCHED_MAX - used;
}

// Append a validated axis config to the time-scheduled crossfade ring.
// Returns 0 on success, -2 if scan window would grow or queue is full
// (caller should flush and use immediate set).
static int
shaper_schedule_append(struct input_shaper *is, char axis
                       , double print_time, double blend_time
                       , const struct shaper_axis_cfg *new_cfg)
{
    if (blend_time < 0.)
        return -1;
    double new_pre = 0., new_post = 0.;
    cfg_scan_window(&new_cfg->sp, &new_cfg->sm, &new_pre, &new_post);
    if (new_pre > is->sk.gen_steps_pre_active + 1e-9
        || new_post > is->sk.gen_steps_post_active + 1e-9)
        return -2;
    struct shaper_schedule *sched = axis == 'x' ? &is->sched_x : &is->sched_y;
    if (!sched->count) {
        struct shaper_transition *base = &sched->entries[0];
        memset(base, 0, sizeof(*base));
        if (axis == 'x') {
            base->cfg.sp = is->sp_x;
            base->cfg.sm = is->sm_x;
            base->cfg.st = is->st_x;
        } else {
            base->cfg.sp = is->sp_y;
            base->cfg.sm = is->sm_y;
            base->cfg.st = is->st_y;
        }
        base->start_time = -1e18;
        base->end_time = -1e18;
        base->inv_blend = 0.;
        sched->count = 1;
    }
    shaper_schedule_prune(is, sched);
    if (sched->count >= SHAPER_SCHED_MAX)
        return -2;
    double prev_end = sched->entries[sched->count - 1].end_time;
    double start_t = print_time - 0.5 * blend_time;
    if (start_t < prev_end)
        start_t = prev_end;
    if (start_t < is->sk.last_flush_time)
        start_t = is->sk.last_flush_time;
    struct shaper_transition *tr = &sched->entries[sched->count++];
    tr->cfg = *new_cfg;
    tr->start_time = start_t;
    tr->end_time = start_t + blend_time;
    tr->inv_blend = blend_time > 1e-9 ? 1.0 / blend_time : 0.;
    shaper_note_generation_time(is);
    return 0;
}

int __visible
input_shaper_schedule_shaper_params(struct stepper_kinematics *sk, char axis
                                    , double print_time, double blend_time
                                    , int n, double a[], double t[])
{
    if (axis != 'x' && axis != 'y')
        return -1;
    struct input_shaper *is = container_of(sk, struct input_shaper, sk);
    if (!(is->orig_sk->active_flags & (axis == 'x' ? AF_X : AF_Y)))
        return 0;
    struct shaper_axis_cfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    if (init_shaper(n, a, t, &cfg.sp))
        return -1;
    return shaper_schedule_append(is, axis, print_time, blend_time, &cfg);
}

int __visible
input_shaper_schedule_smoother_params(struct stepper_kinematics *sk, char axis
                                      , double print_time, double blend_time
                                      , int n, double a[], double t_sm)
{
    if (axis != 'x' && axis != 'y')
        return -1;
    struct input_shaper *is = container_of(sk, struct input_shaper, sk);
    if (!(is->orig_sk->active_flags & (axis == 'x' ? AF_X : AF_Y)))
        return 0;
    struct shaper_axis_cfg cfg;
    memset(&cfg, 0, sizeof(cfg));
    if (init_smoother(n, a, t_sm, &cfg.sm))
        return -1;
    return shaper_schedule_append(is, axis, print_time, blend_time, &cfg);
}

// Set (n >= 2) or clear (n == 0) the belt-stretch kernel of an axis. It is
// the "acceleration / omega^2" term of the smoother already set on that
// axis, as polynomial coefficients over the same window; it is used only
// while a stretch map is set. Returns -1 if the axis has no smoother with
// that window.
int __visible
input_shaper_set_stretch_params(struct stepper_kinematics *sk, char axis
                                , int n, double a[], double t_sm)
{
    if (axis != 'x' && axis != 'y')
        return -1;
    struct input_shaper *is = container_of(sk, struct input_shaper, sk);
    struct smoother *sm = axis == 'x' ? &is->sm_x : &is->sm_y;
    struct smoother *st = axis == 'x' ? &is->st_x : &is->st_y;
    memset(st, 0, sizeof(*st));
    if (!n || !(is->orig_sk->active_flags & (axis == 'x' ? AF_X : AF_Y)))
        return 0;
    double diff = sm->hst - 0.5 * t_sm;
    if (!sm->hst || diff > 1e-9 || diff < -1e-9)
        return -1;
    if (init_smoother_raw(n, a, t_sm, sm->t_offs, st)) {
        memset(st, 0, sizeof(*st));
        return -1;
    }
    return 0;
}

int __visible
input_shaper_schedule_stretch_params(struct stepper_kinematics *sk, char axis
                                     , int n, double a[], double t_sm)
{
    if (axis != 'x' && axis != 'y')
        return -1;
    struct input_shaper *is = container_of(sk, struct input_shaper, sk);
    if (!(is->orig_sk->active_flags & (axis == 'x' ? AF_X : AF_Y)))
        return 0;
    struct shaper_schedule *sched = axis == 'x' ? &is->sched_x : &is->sched_y;
    if (!sched->count)
        return input_shaper_set_stretch_params(sk, axis, n, a, t_sm);
    struct shaper_axis_cfg *cfg = &sched->entries[sched->count - 1].cfg;
    memset(&cfg->st, 0, sizeof(cfg->st));
    if (!n)
        return 0;
    double diff = cfg->sm.hst - 0.5 * t_sm;
    if (!cfg->sm.hst || diff > 1e-9 || diff < -1e-9)
        return -1;
    if (init_smoother_raw(n, a, t_sm, cfg->sm.t_offs, &cfg->st)) {
        memset(&cfg->st, 0, sizeof(cfg->st));
        return -1;
    }
    return 0;
}

// Set (nx, ny >= 1) or clear (nx == 0) the stretch map: grid coordinates
// in ascending order and, per axis, the gain (f_ref / f_local)^2 - 1 at
// each grid point, row by row along y.
int __visible
input_shaper_set_stretch_map(struct stepper_kinematics *sk, int nx, int ny
                             , double xs[], double ys[]
                             , double gain_x[], double gain_y[])
{
    struct input_shaper *is = container_of(sk, struct input_shaper, sk);
    memset(&is->smap, 0, sizeof(is->smap));
    if (!nx)
        return 0;
    if (nx < 1 || ny < 1 || nx > STRETCH_MAP_MAX || ny > STRETCH_MAP_MAX)
        return -1;
    int i;
    for (i = 1; i < nx; ++i)
        if (!(xs[i] > xs[i-1]))
            return -1;
    for (i = 1; i < ny; ++i)
        if (!(ys[i] > ys[i-1]))
            return -1;
    memcpy(is->smap.xs, xs, nx * sizeof(double));
    memcpy(is->smap.ys, ys, ny * sizeof(double));
    memcpy(is->smap.gain_x, gain_x, nx * ny * sizeof(double));
    memcpy(is->smap.gain_y, gain_y, nx * ny * sizeof(double));
    is->smap.ny = ny;
    is->smap.nx = nx;
    return 0;
}

// Set (nx, ny >= 1) or clear (nx == 0) the CoreXY off-diagonal belt-stretch
// cross-coupling grid sigma(x, y). Must match an active stretch_map grid when
// one is set, or installs xs/ys with zero diagonal gains when none is set.
int __visible
input_shaper_set_cross_map(struct stepper_kinematics *sk, int nx, int ny
                           , double xs[], double ys[], double cross_xy[])
{
    struct input_shaper *is = container_of(sk, struct input_shaper, sk);
    is->smap.has_cross = 0;
    memset(is->smap.cross_xy, 0, sizeof(is->smap.cross_xy));
    if (!nx)
        return 0;
    if (nx < 1 || ny < 1 || nx > STRETCH_MAP_MAX || ny > STRETCH_MAP_MAX)
        return -1;
    int i;
    for (i = 1; i < nx; ++i)
        if (!(xs[i] > xs[i-1]))
            return -1;
    for (i = 1; i < ny; ++i)
        if (!(ys[i] > ys[i-1]))
            return -1;
    if (is->smap.nx) {
        if (is->smap.nx != nx || is->smap.ny != ny)
            return -1;
        for (i = 0; i < nx; ++i) {
            double d = is->smap.xs[i] - xs[i];
            if (d > 1e-9 || d < -1e-9)
                return -1;
        }
        for (i = 0; i < ny; ++i) {
            double d = is->smap.ys[i] - ys[i];
            if (d > 1e-9 || d < -1e-9)
                return -1;
        }
    } else {
        memset(&is->smap, 0, sizeof(is->smap));
        memcpy(is->smap.xs, xs, nx * sizeof(double));
        memcpy(is->smap.ys, ys, ny * sizeof(double));
        is->smap.ny = ny;
        is->smap.nx = nx;
    }
    int ntot = nx * ny;
    uint8_t nonzero = 0;
    for (i = 0; i < ntot; ++i) {
        double v = cross_xy[i];
        if (v > 0.95 || v < -0.95 || !(v == v))
            return -1;
        is->smap.cross_xy[i] = v;
        if (v != 0.)
            nonzero = 1;
    }
    is->smap.has_cross = nonzero;
    return 0;
}

struct stepper_kinematics * __visible
input_shaper_alloc(void)
{
    struct input_shaper *is = malloc(sizeof(*is));
    memset(is, 0, sizeof(*is));
    is->m.move_t = 2. * DUMMY_T;
    return &is->sk;
}
