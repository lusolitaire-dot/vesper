//! Parity gate for the Rust policy head: every legal move's raw weight sum
//! must match the Python trainer's values (`tests/policy_fixtures.rs`).
//!
//! A mismatch means the Rust feature port diverges from the trained model, so
//! the weights would be applied to the wrong features.

include!("policy_fixtures.rs");

use tempest::policy;
use tempest::position::Position;

#[test]
fn rust_policy_matches_python_feature_sums() {
    let mut checked = 0usize;

    for (fen, moves) in FIXTURES {
        let pos = Position::from_fen(fen);
        let ctx = policy::Ctx::new(&pos);
        for (uci, want) in *moves {
            let m = pos
                .parse_uci_move(uci)
                .unwrap_or_else(|| panic!("{uci} should be legal in {fen}"));
            let got = ctx.raw_score(&pos, m);
            assert_eq!(got, *want, "fen={fen} move={uci}");
            checked += 1;
        }
    }

    assert!(checked > 120, "expected >120 parity checks, got {checked}");
}
