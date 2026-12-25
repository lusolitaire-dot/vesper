//! Perft: the correctness oracle.

use crate::movegen::MoveList;
use crate::position::Position;

pub fn perft(pos: &mut Position, depth: u32) -> u64 {
    if depth == 0 {
        return 1;
    }
    let mut ml = MoveList::new();
    pos.generate_pseudo(&mut ml);
    let mut nodes = 0u64;
    for i in 0..ml.len {
        let m = ml.get(i);
        pos.make_move(m);
        if !pos.in_check(pos.stm.flip()) {
            nodes += if depth == 1 {
                1
            } else {
                perft(pos, depth - 1)
            };
        }
        pos.unmake_move(m);
    }
    nodes
}

pub fn divide(pos: &mut Position, depth: u32) -> u64 {
    let mut ml = MoveList::new();
    pos.generate_pseudo(&mut ml);
    let mut total = 0u64;
    let mut legal: Vec<(String, u64)> = Vec::new();
    for i in 0..ml.len {
        let m = ml.get(i);
        pos.make_move(m);
        if !pos.in_check(pos.stm.flip()) {
            let n = if depth <= 1 { 1 } else { perft(pos, depth - 1) };
            total += n;
            legal.push((pos.format_uci_move(m), n));
        }
        pos.unmake_move(m);
    }
    legal.sort();
    for (mv, n) in legal {
        println!("{:<6} {}", mv, n);
    }
    println!("\nTotal: {}", total);
    total
}
