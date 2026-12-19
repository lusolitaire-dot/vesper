use tempest::chromatique;
use tempest::position::Position;

fn main() {
    for fen in [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r1bqkb1r/pp1ppppp/2n2n2/2p5/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 3 4",
        "6k1/5ppp/8/8/8/8/5PPP/6K1 w - - 0 1",
        "8/2p2ppk/1p5p/p7/P1P5/1P3P1P/5PK1/3q4 w - - 0 1",
    ] {
        let pos = Position::from_fen(fen);
        let x = chromatique::features(&pos);
        let ev = chromatique::evaluate(&pos);
        let tail: Vec<String> = x[768..820].iter().map(|v| format!("{v:.4}")).collect();
        println!("{fen}\n  eval={ev}\n  tail={}", tail.join(","));
    }
}
