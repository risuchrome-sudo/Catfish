use catfish::bitboard::init;
use catfish::board::Position;
use catfish::book::{polyglot_key, probe, probe_with_roll};
use catfish::movegen::{generate, MoveList};
use catfish::types::*;

fn play(pos: &mut Position, uci: &str) {
    let want = parse_move(uci).expect("bad uci");
    let mut list = MoveList::default();
    generate(pos, &mut list);
    for &mv in list.as_slice() {
        if mv.from() == want.from() && mv.to() == want.to() {
            if want.is_promotion() && mv.promo_ptype() != want.promo_ptype() {
                continue;
            }
            let mut after = pos.clone();
            after.make(mv);
            if !after.mover_in_check(pos.side) {
                *pos = after;
                return;
            }
        }
    }
    panic!("illegal move {uci}");
}

#[test]
fn polyglot_keys_match_reference() {
    init();
    let cases: [(&[&str], u64); 4] = [
        (&[], 0x463b_9618_1691_fc9c),
        (&["e2e4"], 0x823c_9b50_fd11_4196),
        (&["e2e4", "e7e5", "g1f3", "b8c6", "f1b5"], 0x4b13_76a1_7217_ee1d),
        (&["d2d4", "g8f6", "c2c4", "e7e6"], 0x22b4_e052_f18f_ab1d),
    ];
    for (moves, expected) in cases {
        let mut pos = Position::startpos();
        for m in moves {
            play(&mut pos, m);
        }
        assert_eq!(polyglot_key(&pos), expected, "moves {:?}", moves);
    }
}

#[test]
fn embedded_book_plays_legal_theory() {
    init();
    let mut pos = Position::startpos();
    let book = catfish::book::EMBEDDED_BOOK;
    assert!(book.len() >= 16);
    let first = probe(&pos, book).expect("book move in start position");
    let first_uci = first.uci();
    assert!(
        ["e2e4", "d2d4", "g1f3", "c2c4"].contains(&first_uci.as_str()),
        "unexpected first book move {first_uci}"
    );
    // Follow a book line for several plies; every move must be legal.
    for _ in 0..8 {
        let Some(mv) = probe(&pos, book) else {
            break;
        };
        let uci = mv.uci();
        play(&mut pos, &uci);
    }
    // Same position always yields the same weighted candidates; roll=0 is deterministic.
    let mut p2 = Position::startpos();
    assert!(probe_with_roll(&p2, book, 0).is_some());
    // A position far outside opening theory has no entry.
    p2 = Position::from_fen("8/8/8/8/8/4k3/4p3/4K3 w - - 0 60").unwrap();
    assert!(probe(&p2, book).is_none());
    // Empty or truncated book data is handled safely.
    assert!(probe(&Position::startpos(), &[]).is_none());
    assert!(probe(&Position::startpos(), &[0u8; 15]).is_none());
}
