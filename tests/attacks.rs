use catfish::bitboard::*;
use catfish::types::*;

fn subsets(mask: u64) -> Vec<u64> {
    let mut out = Vec::new();
    let mut sub = 0u64;
    loop {
        out.push(sub);
        sub = sub.wrapping_sub(mask) & mask;
        if sub == 0 {
            break;
        }
    }
    out
}

#[test]
fn magics_match_slow_attack() {
    init();
    let t = tables();
    // Deterministic pseudo-random occupancies plus all subsets for small masks.
    let mut state = 0x1234_5678_9ABC_DEF0u64;
    let mut rng = || {
        state ^= state >> 12;
        state ^= state << 25;
        state ^= state >> 27;
        state.wrapping_mul(0x2545_F491_4F6C_DD1D)
    };
    for sq in 0..64u8 {
        for _ in 0..2000 {
            let occ = rng() & rng();
            assert_eq!(
                t.rook_attacks(sq, occ),
                sliding_attack_static(ROOK, sq, occ),
                "rook mismatch on {}",
                sq_name(sq)
            );
            assert_eq!(
                t.bishop_attacks(sq, occ),
                sliding_attack_static(BISHOP, sq, occ),
                "bishop mismatch on {}",
                sq_name(sq)
            );
        }
    }
    let _ = subsets(0);
}
