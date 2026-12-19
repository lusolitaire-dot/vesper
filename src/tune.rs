//! Texel tuning for the handcrafted evaluation.
//!
//! The HCE is a linear model: every term is a coefficient on a position count,
//! and the game-phase taper is a fixed per-position weight. `counts` extracts
//! those (white-minus-black) counts once per position; the tuner then minimises
//! the squared error between a logistic of the evaluation and the game result,
//! with coordinate descent — Texel's method. Positions come from an EPD file of
//! the form `<fen> c9 "1-0";` (results are White POV). This is exactly the
//! evaluation the engine uses, so tuned integers can be applied directly.

use crate::bitboard::*;
use crate::eval::*;
use crate::position::Position;
use crate::types::*;

/// Sparse evaluator counts in White-minus-Black form.
/// Returns `(phase, [(flat parameter index, count), ...])`.
pub fn counts(pos: &Position) -> (i32, Vec<(u16, i32)>) {
    let t = crate::eval::tables();
    let mut d = [0i32; NPARAM];

    for c in [Color::White, Color::Black] {
        let sign = if c == Color::White { 1 } else { -1 };
        let us = c.idx();

        for pt in [PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING] {
            let mut b = pos.bb[piece_index(c, pt) as usize];
            while b != 0 {
                let s = pop_lsb(&mut b);
                let idx = if c == Color::White {
                    s as usize
                } else {
                    (s ^ 56) as usize
                };
                d[IDX_MAT_MG + pt] += sign;
                d[IDX_MAT_EG + pt] += sign;
                d[IDX_PST_MG + pt * 64 + idx] += sign;
                d[IDX_PST_EG + pt * 64 + idx] += sign;
            }
        }

        let occ_us = pos.occ[us];
        let occ_all = pos.occ[2];

        let mut b = pos.bb[piece_index(c, KNIGHT) as usize];
        while b != 0 {
            let s = pop_lsb(&mut b);
            let mob = (crate::bitboard::tables().knight[s as usize] & !occ_us).count_ones() as i32;
            d[IDX_MOB_MG + KNIGHT] += sign * mob;
            d[IDX_MOB_EG + KNIGHT] += sign * mob;
        }
        let mut b = pos.bb[piece_index(c, BISHOP) as usize];
        while b != 0 {
            let s = pop_lsb(&mut b);
            let mob = (crate::magics::bishop_attacks(s, occ_all) & !occ_us).count_ones() as i32;
            d[IDX_MOB_MG + BISHOP] += sign * mob;
            d[IDX_MOB_EG + BISHOP] += sign * mob;
        }
        let mut b = pos.bb[piece_index(c, ROOK) as usize];
        while b != 0 {
            let s = pop_lsb(&mut b);
            let mob = (crate::magics::rook_attacks(s, occ_all) & !occ_us).count_ones() as i32;
            d[IDX_MOB_MG + ROOK] += sign * mob;
            d[IDX_MOB_EG + ROOK] += sign * mob;
        }
        let mut b = pos.bb[piece_index(c, QUEEN) as usize];
        while b != 0 {
            let s = pop_lsb(&mut b);
            let mob = (crate::magics::queen_attacks(s, occ_all) & !occ_us).count_ones() as i32;
            d[IDX_MOB_MG + QUEEN] += sign * mob;
            d[IDX_MOB_EG + QUEEN] += sign * mob;
        }

        if pos.bb[piece_index(c, BISHOP) as usize].count_ones() >= 2 {
            d[IDX_BISHOP_MG] += sign;
            d[IDX_BISHOP_EG] += sign;
        }

        let our_pawns = pos.bb[piece_index(c, PAWN) as usize];
        let their_pawns = pos.bb[piece_index(c.flip(), PAWN) as usize];
        let mut per_file = [0i32; 8];
        let mut b = our_pawns;
        while b != 0 {
            let s = pop_lsb(&mut b);
            per_file[file_of(s) as usize] += 1;

            if t.adjacent_files[file_of(s) as usize] & !file_bb(file_of(s)) & our_pawns == 0 {
                d[IDX_ISO_MG] += sign;
                d[IDX_ISO_EG] += sign;
            }
            if t.forward[us][s as usize] & their_pawns == 0 {
                let r = rank_of(s) as usize;
                let rr = if c == Color::White { r } else { 7 - r };
                d[IDX_PASSED_MG + rr] += sign;
                d[IDX_PASSED_EG + rr] += sign;
            }
        }
        for f in 0..8 {
            if per_file[f] > 1 {
                let extra = per_file[f] - 1;
                d[IDX_DBL_MG] += sign * extra;
                d[IDX_DBL_EG] += sign * extra;
            }
        }

        let ksq = pos.king_sq[us];
        let shield = (t.shield[us][ksq as usize] & our_pawns).count_ones() as i32;
        d[IDX_SHIELD_MG] += sign * shield;
        let near = crate::bitboard::tables().king[ksq as usize];
        let attackers = (near & pos.occ[us ^ 1]).count_ones() as i32;
        d[IDX_ATTACKER_MG] += sign * attackers;
    }

    let ph = crate::eval::phase(pos);
    let mut v = Vec::with_capacity(64);
    for i in 0..NPARAM {
        if d[i] != 0 {
            v.push((i as u16, d[i]));
        }
    }
    (ph, v)
}

#[inline]
fn is_mg(i: usize) -> bool {
    (i >= IDX_MAT_MG && i < IDX_MAT_EG)
        || (i >= IDX_PST_MG && i < IDX_PST_EG)
        || (i >= IDX_MOB_MG && i < IDX_MOB_EG)
        || (i >= IDX_PASSED_MG && i < IDX_PASSED_EG)
        || i == IDX_BISHOP_MG
        || i == IDX_ISO_MG
        || i == IDX_DBL_MG
        || i == IDX_SHIELD_MG
        || i == IDX_ATTACKER_MG
}

/// Counts-based evaluator, used by the tuner and the parity test.
pub fn evaluate_with(pos: &Position, p: &Params) -> i32 {
    let (ph, c) = counts(pos);
    let mut mg = 0i64;
    let mut eg = 0i64;
    for &(i, n) in &c {
        let i = i as usize;
        if is_mg(i) {
            mg += p.v[i] as i64 * n as i64;
        } else {
            eg += p.v[i] as i64 * n as i64;
        }
    }
    let base = ((mg * ph as i64 + eg * (24 - ph) as i64) / 24) as i32;
    let signed = if pos.stm == Color::White { base } else { -base };
    signed + p.v[IDX_TEMPO]
}

#[inline]
fn expected(score: f64, scale: f64) -> f64 {
    // Texel's logistic: 1 / (1 + 10^(-score/scale)).
    1.0 / (1.0 + (-score / scale * std::f64::consts::LN_10).exp())
}

#[inline]
fn initial_step(i: usize) -> i32 {
    if i >= IDX_MAT_MG && i < IDX_MAT_EG {
        8
    } else if i >= IDX_PST_MG && i < IDX_PST_EG {
        4
    } else if i >= IDX_MOB_MG && i < IDX_MOB_EG {
        2
    } else if i >= IDX_PASSED_MG && i < IDX_PASSED_EG {
        4
    } else {
        4
    }
}

struct Datum {
    /// Current model score, side-to-move POV.
    s: f64,
    /// Game result from the side to move's POV (1 win, 0.5 draw, 0 loss).
    target: f64,
}

fn parse_epd(line: &str) -> Option<(String, f64)> {
    let mut it = line.split_whitespace();
    let board = it.next()?;
    let stm = it.next()?;
    let castling = it.next()?;
    let ep = it.next()?;
    let fen = format!("{} {} {} {}", board, stm, castling, ep);
    let result = if line.contains("\"1-0\"") {
        1.0
    } else if line.contains("\"0-1\"") {
        0.0
    } else if line.contains("\"1/2-1/2\"") {
        0.5
    } else {
        return None;
    };
    Some((fen, result))
}

fn build(
    rows: &[(String, f64)],
    p: &Params,
) -> (Vec<Datum>, Vec<Vec<(u32, i32)>>) {
    let mut data = Vec::with_capacity(rows.len());
    let mut lists: Vec<Vec<(u32, i32)>> = vec![Vec::new(); NPARAM];

    for (fen, res_white) in rows {
        let pos = Position::from_fen(fen);
        if pos.bb[piece_index(Color::White, KING) as usize].count_ones() != 1
            || pos.bb[piece_index(Color::Black, KING) as usize].count_ones() != 1
        {
            continue;
        }
        if pos.in_check(pos.stm) {
            continue;
        }
        let white = pos.stm == Color::White;
        let sign = if white { 1.0 } else { -1.0 };
        let target = if white { *res_white } else { 1.0 - *res_white };

        let (ph, c) = counts(&pos);
        let mut mg = 0i64;
        let mut eg = 0i64;
        for &(i, n) in &c {
            let i = i as usize;
            let w = if is_mg(i) { ph } else { 24 - ph };
            let coeff = (n as f64 * w as f64 * sign) as i32;
            if coeff != 0 {
                lists[i].push((data.len() as u32, coeff));
            }
            if is_mg(i) {
                mg += p.v[i] as i64 * n as i64;
            } else {
                eg += p.v[i] as i64 * n as i64;
            }
        }
        let base = ((mg * ph as i64 + eg * (24 - ph) as i64) / 24) as f64;
        let s = sign * base + p.v[IDX_TEMPO] as f64;
        lists[IDX_TEMPO].push((data.len() as u32, 24));
        data.push(Datum { s, target });
    }
    (data, lists)
}

fn trial(
    i: usize,
    d: i32,
    lists: &[Vec<(u32, i32)>],
    data: &[Datum],
    base_loss: &[f64],
    scale: f64,
) -> f64 {
    let mut delta = 0.0;
    for &(pi, cf) in &lists[i] {
        let pi = pi as usize;
        let ns = data[pi].s + (d as f64) * (cf as f64) / 24.0;
        let e = expected(ns, scale) - data[pi].target;
        delta += e * e - base_loss[pi];
    }
    delta
}

fn apply(
    i: usize,
    d: i32,
    lists: &[Vec<(u32, i32)>],
    data: &mut [Datum],
    base_loss: &mut [f64],
    total: &mut f64,
    scale: f64,
) {
    for &(pi, cf) in &lists[i] {
        let pi = pi as usize;
        let ns = data[pi].s + (d as f64) * (cf as f64) / 24.0;
        data[pi].s = ns;
        let e = expected(ns, scale) - data[pi].target;
        let nl = e * e;
        *total += nl - base_loss[pi];
        base_loss[pi] = nl;
    }
}

fn holdout_loss(rows: &[(String, f64)], p: &Params, scale: f64) -> f64 {
    let mut sum = 0.0;
    let mut n = 0usize;
    for (fen, res_white) in rows {
        let pos = Position::from_fen(fen);
        if pos.in_check(pos.stm) {
            continue;
        }
        let s = evaluate_with(&pos, p) as f64;
        let target = if pos.stm == Color::White {
            *res_white
        } else {
            1.0 - *res_white
        };
        let e = expected(s, scale) - target;
        sum += e * e;
        n += 1;
    }
    sum / n.max(1) as f64
}

fn write_params(path: &str, p: &Params) {
    use std::io::Write;
    let mut f = std::fs::File::create(path).expect("cannot create output");
    for v in p.v.iter() {
        writeln!(f, "{}", v).expect("write");
    }
}

pub fn run(args: &[String]) {
    let mut epd = "tools/data/quiet-labeled.epd".to_string();
    let mut train = 200_000usize;
    let mut holdout = 25_000usize;
    let mut iters = 40usize;
    let mut scale = 400.0f64;
    let mut out = "tools/data/hce_params.txt".to_string();
    let mut init_tuned = false;
    let mut patience = 4usize;

    let mut i = 0;
    while i < args.len() {
        let a = args[i].as_str();
        let next = |i: &mut usize| -> String {
            *i += 1;
            args.get(*i).cloned().unwrap_or_default()
        };
        match a {
            "--epd" => epd = next(&mut i),
            "--train" => train = next(&mut i).parse().unwrap_or(train),
            "--holdout" => holdout = next(&mut i).parse().unwrap_or(holdout),
            "--iters" => iters = next(&mut i).parse().unwrap_or(iters),
            "--scale" => scale = next(&mut i).parse().unwrap_or(scale),
            "--out" => out = next(&mut i),
            "--patience" => patience = next(&mut i).parse().unwrap_or(patience),
            "--init" => init_tuned = next(&mut i) == "tuned",
            "--help" | "-h" => {
                println!(
                    "usage: tempest tune [--epd FILE] [--train N] [--holdout N] \
                     [--iters N] [--scale CP] [--out FILE] [--init rules|tuned] [--patience N]"
                );
                return;
            }
            other => panic!("unknown tune argument {other}"),
        }
        i += 1;
    }

    let text = std::fs::read_to_string(&epd).expect("cannot read EPD");
    let lines: Vec<&str> = text.lines().collect();
    let want = train + holdout;
    let stride = (lines.len() / want.max(1)).max(1);

    let mut train_rows: Vec<(String, f64)> = Vec::with_capacity(train);
    let mut hold_rows: Vec<(String, f64)> = Vec::with_capacity(holdout);
    for (j, line) in lines.iter().step_by(stride).enumerate() {
        if let Some(row) = parse_epd(line) {
            if j % 10 == 0 {
                if hold_rows.len() < holdout {
                    hold_rows.push(row);
                }
            } else if train_rows.len() < train {
                train_rows.push(row);
            }
        }
        if train_rows.len() >= train && hold_rows.len() >= holdout {
            break;
        }
    }

    let mut p = if init_tuned {
        params().clone()
    } else {
        Params::rules()
    };

    let (mut data, lists) = build(&train_rows, &p);
    println!(
        "loaded {} train / {} holdout positions (stride {})",
        data.len(),
        hold_rows.len(),
        stride
    );

    let mut base_loss: Vec<f64> = data
        .iter()
        .map(|d| {
            let e = expected(d.s, scale) - d.target;
            e * e
        })
        .collect();
    let mut total: f64 = base_loss.iter().sum();
    let mut steps: Vec<i32> = (0..NPARAM).map(initial_step).collect();

    let mut best_loss = total / data.len() as f64;
    let mut best = p.clone();
    let mut best_hold = holdout_loss(&hold_rows, &p, scale);
    let mut stale = 0usize;
    println!(
        "iter  0  train {:.6}  holdout {:.6}",
        best_loss, best_hold
    );

    for iter in 1..=iters {
        let mut improved = false;
        for i in 0..NPARAM {
            if lists[i].is_empty() {
                continue;
            }
            let st = steps[i];
            let dp = trial(i, st, &lists, &data, &base_loss, scale);
            let dm = trial(i, -st, &lists, &data, &base_loss, scale);
            let (d, delta) = if dp <= dm {
                (st, dp)
            } else {
                (-st, dm)
            };
            if delta < -1e-12 {
                apply(
                    i,
                    d,
                    &lists,
                    &mut data,
                    &mut base_loss,
                    &mut total,
                    scale,
                );
                p.v[i] += d;
                improved = true;
            }
        }

        let loss = total / data.len() as f64;
        let hold = holdout_loss(&hold_rows, &p, scale);
        println!("iter {:2}  train {:.6}  holdout {:.6}", iter, loss, hold);

        if hold < best_hold - 1e-9 {
            best_hold = hold;
            best = p.clone();
            stale = 0;
        } else {
            stale += 1;
        }

        if !improved {
            let mut any = false;
            for s in steps.iter_mut() {
                if *s > 1 {
                    *s = ((*s) + 1) / 2;
                    any = true;
                }
            }
            if !any {
                println!("converged (integer steps exhausted)");
                break;
            }
        }

        if stale >= patience {
            println!("holdout stopped improving; restoring best");
            break;
        }
        if loss < best_loss {
            best_loss = loss;
        }
    }

    write_params(&out, &best);
    println!("wrote {} parameters to {}", NPARAM, out);
    println!(
        "final: train {:.6}  holdout {:.6}",
        total / data.len() as f64,
        best_hold
    );
    println!(
        "material pawn {}/{} knight {}/{} bishop {}/{} rook {}/{} queen {}/{} tempo {}",
        best.v[IDX_MAT_MG + PAWN],
        best.v[IDX_MAT_EG + PAWN],
        best.v[IDX_MAT_MG + KNIGHT],
        best.v[IDX_MAT_EG + KNIGHT],
        best.v[IDX_MAT_MG + BISHOP],
        best.v[IDX_MAT_EG + BISHOP],
        best.v[IDX_MAT_MG + ROOK],
        best.v[IDX_MAT_EG + ROOK],
        best.v[IDX_MAT_MG + QUEEN],
        best.v[IDX_MAT_EG + QUEEN],
        best.v[IDX_TEMPO]
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::eval::evaluate_hce;

    #[test]
    fn counts_match_direct_eval() {
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r1bqkbnr/pppp1ppp/2n5/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "8/P6k/8/8/8/8/6K1/8 w - - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "4k3/8/8/8/8/8/4P3/4K3 b - - 0 1",
        ];
        for fen in fens {
            let pos = Position::from_fen(fen);
            let direct = evaluate_hce(&pos, params());
            let counted = evaluate_with(&pos, params());
            assert_eq!(direct, counted, "{fen}");
        }
    }
}
