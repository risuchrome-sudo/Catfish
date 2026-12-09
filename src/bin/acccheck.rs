// Checks that carrying the accumulator along a move sequence equals a full rebuild.
use catfish::board::Position;
use catfish::movegen::{generate, MoveList};
use catfish::sfnet::SfNet;

fn main() {
    catfish::bitboard::init();
    let net = SfNet::load(&std::env::args().nth(1).unwrap_or_else(|| "nets/sf.nnue".into()))
        .expect("net");
    let mut pos = Position::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1").unwrap();
    let mut list = MoveList::default();
    let mut incr = [[0i16; 1024]; 2];
    let mut full = [[0i16; 1024]; 2];
    let mut feats = [net.feats(&pos, 0), net.feats(&pos, 1)];
    for slot in 0..2 {
        net.refresh_acc(&pos, slot as u8, &mut incr[slot]);
    }
    let mut seed: u64 = 7;
    let mut bad = 0;
    for ply in 0..300 {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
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
        pos.make(legal[(seed >> 33) as usize % legal.len()]);
        let perspectives = [pos.side, pos.side ^ 1];
        for (slot, &p) in perspectives.iter().enumerate() {
            let cur = net.feats(&pos, p);
            let prev_acc = incr[slot];
            net.update_acc(&feats[slot], &cur, &prev_acc, &mut incr[slot]);
            net.refresh_acc(&pos, p, &mut full[slot]);
            if incr[slot] != full[slot] {
                bad += 1;
                if bad == 1 {
                    println!("ply {ply} perspective {p} diverged");
                    let d = incr[slot].iter().zip(full[slot].iter()).position(|(a, b)| a != b);
                    println!("  first diff at {:?}: incr {:?} full {:?}", d.map(|i| (i, incr[slot][i], full[slot][i])), d, d);
                }
            }
            feats[slot] = cur;
        }
    }
    println!("{bad} divergences over the sequence");
}
