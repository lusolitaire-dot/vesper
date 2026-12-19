use std::io::{self, BufRead};
use tempest::chromatique;
use tempest::position::Position;
fn main() {
    let stdin = io::stdin();
    for line in stdin.lock().lines() {
        let fen = line.unwrap();
        let fen = fen.trim();
        if fen.is_empty() { continue; }
        let pos = Position::from_fen(fen);
        println!("{} {}", chromatique::evaluate(&pos), fen);
    }
}
