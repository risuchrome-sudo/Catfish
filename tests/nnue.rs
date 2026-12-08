//! The Rust inference path must reproduce the training-side arithmetic exactly.
//! `tools/check_nnue.py` writes both the fixture net and the expected scores.

use catfish::nnue::*;

fn parse_board(s: &str) -> [u8; 64] {
    let mut b = [catfish::types::EMPTY; 64];
    for (i, ch) in s.bytes().enumerate() {
        if ch == b'.' {
            continue;
        }
        let idx = catfish::board::PIECE_CHARS
            .iter()
            .position(|&c| c == ch)
            .expect("board char is a piece");
        b[i] = idx as u8;
    }
    b
}

fn fixture_net() -> Nnue {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/nets/test.nnue");
    Nnue::load(path).expect("fixture net loads")
}

/// An untrained network's numbers must be identical either way: this test only
/// checks that the incremental update and a full rebuild agree.
fn trained_net_or_fixture() -> Nnue {
    // The fixture has fixed weights, so it is the reproducible choice here.
    fixture_net()
}

#[test]
fn incremental_update_matches_rebuild() {
    use catfish::board::Position;
    use catfish::movegen::{generate, MoveList};

    let net = trained_net_or_fixture();
    let mut pos = Position::startpos();
    let mut acc = vec![0i32; 2 * HIDDEN];
    for persp in 0..2 {
        net.refresh(&mut acc[persp * HIDDEN..(persp + 1) * HIDDEN], persp, &pos.board);
    }

    // Walk a few plies, each time comparing the pushed accumulator with a
    // rebuild from the new board.
    let mut rng: u64 = 0x2545_F491_4F6C_DD1D;
    for _ in 0..40 {
        let before = pos.board;
        let mut list = MoveList::default();
        generate(&pos, &mut list);
        let mut legal: Vec<_> = (0..list.len)
            .map(|i| list.moves[i])
            .filter(|&m| {
                let u = pos.make(m);
                let ok = !pos.mover_in_check(if pos.side == 0 { 1 } else { 0 });
                pos.unmake(u);
                ok
            })
            .collect();
        if legal.is_empty() {
            break;
        }
        rng ^= rng >> 12;
        rng ^= rng << 25;
        rng ^= rng >> 27;
        let mv = legal.remove((rng % legal.len() as u64) as usize);
        pos.make(mv);

        let mut next = vec![0i32; 2 * HIDDEN];
        net.push(&acc, &mut next, &before, &pos.board);
        for persp in 0..2 {
            let mut want = vec![0i32; HIDDEN];
            net.refresh(&mut want, persp, &pos.board);
            assert_eq!(
                &next[persp * HIDDEN..(persp + 1) * HIDDEN],
                &want[..],
                "perspective {} after move {}",
                persp,
                mv.0
            );
        }
        acc = next;
    }
}

#[test]
fn rust_matches_python_reference() {
    let net = fixture_net();
    let fixture = include_str!("nnue_expected.txt");

    for line in fixture.lines().filter(|l| !l.trim().is_empty()) {
        let mut it = line.split_whitespace();
        let board_s = it.next().unwrap();
        let side = it.next().unwrap();
        let want: i32 = it.next().unwrap().parse().unwrap();

        let board = parse_board(board_s);
        let persp = if side == "b" { 1 } else { 0 };
        let mut acc = vec![0i32; 2 * HIDDEN];
        for p in 0..2 {
            net.refresh(&mut acc[p * HIDDEN..(p + 1) * HIDDEN], p, &board);
        }
        assert_eq!(net.eval(&acc, persp), want, "board {}", board_s);
    }
}
