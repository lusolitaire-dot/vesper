//! Temporary audit helper: print the raw policy feature sum for every legal
//! move of each FEN on stdin, so the Rust port can be diffed against Python on
//! arbitrary positions (not just the 5 root fixtures).
use std::io::{self, BufRead};

use tempest::policy;
use tempest::position::Position;

fn main() {
    let stdin = io::stdin();
    for line in stdin.lock().lines() {
        let fen = line.unwrap();
        let fen = fen.trim();
        if fen.is_empty() {
            continue;
        }
        let pos = Position::from_fen(fen);
        let ctx = policy::Ctx::new(&pos);
        let mut out = String::new();
        let mut ml = tempest::movegen::MoveList::new();
        pos.generate_pseudo(&mut ml);
        for i in 0..ml.len {
            let m = ml.get(i);
            let mut p = pos.clone();
            if !p.is_legal(m) {
                continue;
            }
            let s = ctx.raw_score(&pos, m);
            out.push_str(&format!("{}:{},", m.to_uci(), s));
        }
        println!("{fen}\t{out}");
    }
}
