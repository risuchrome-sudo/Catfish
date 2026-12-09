// Plays random legal games and prints the FEN of every visited position.
use catfish::board::Position;
use catfish::movegen::{generate, MoveList};
use std::io::Write;

fn main() {
    let games: u32 = std::env::args().nth(1).and_then(|s| s.parse().ok()).unwrap_or(20);
    let mut seed: u64 = std::env::args().nth(2).and_then(|s| s.parse().ok()).unwrap_or(12345);
    let start = std::env::args()
        .nth(3)
        .unwrap_or_else(|| "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1".to_string());
    catfish::bitboard::init();
    let mut out = std::io::stdout();
    let mut list = MoveList::default();
    for _ in 0..games {
        let mut pos = Position::from_fen(&start).unwrap();
        for _ply in 0..60 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            list.clear();
            generate(&pos, &mut list);
            let mut legal = Vec::new();
            for &mv in list.as_slice() {
                let mover = pos.side;
                let u = pos.make(mv);
                if !pos.mover_in_check(mover) {
                    legal.push(mv);
                }
                pos.unmake(u);
            }
            if legal.is_empty() {
                break;
            }
            let mv = legal[(seed >> 33) as usize % legal.len()];
            pos.make(mv);
            writeln!(out, "{}", pos.to_fen()).unwrap();
        }
    }
}
