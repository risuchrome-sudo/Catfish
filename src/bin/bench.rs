use catfish::board::Position;
use catfish::sfnet::{Feats, SfNet};
use std::time::Instant;

fn main() {
    catfish::bitboard::init();
    let net = SfNet::load(&std::env::args().nth(1).unwrap_or_else(|| "nets/sf.nnue".into())).expect("net");
    let pos = Position::from_fen("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4").unwrap();
    let n = 20000;

    let t = Instant::now();
    for _ in 0..n {
        std::hint::black_box(net.eval(&pos));
    }
    println!("full eval      {:>7.2} us", t.elapsed().as_secs_f64() * 1e6 / n as f64);

    let t = Instant::now();
    for _ in 0..n {
        std::hint::black_box(net.feats(&pos, 0));
    }
    println!("feats/persp    {:>7.2} us", t.elapsed().as_secs_f64() * 1e6 / n as f64);

    let mut a = [0i16; 1024];
    let t = Instant::now();
    for _ in 0..n {
        net.refresh_acc(&pos, 0, &mut a);
    }
    println!("refresh/persp  {:>7.2} us", t.elapsed().as_secs_f64() * 1e6 / n as f64);

    let f: Feats = net.feats(&pos, 0);
    let mut b = [0i16; 1024];
    let t = Instant::now();
    for _ in 0..n {
        net.update_acc(&f, &f, &a, &mut b);
    }
    println!("update(no-op)  {:>7.2} us", t.elapsed().as_secs_f64() * 1e6 / n as f64);

    let a0 = [0i16; 1024];
    let a1 = [0i16; 1024];
    net.refresh_acc(&pos, 0, &mut b);
    let mut w = [0i16; 1024];
    let mut bl = [0i16; 1024];
    net.refresh_acc(&pos, 0, &mut w);
    net.refresh_acc(&pos, 1, &mut bl);
    let fwd = net.forward(&pos, [&w, &bl]);
    let full = net.eval(&pos);
    println!("eval={full} forward_from_refresh={fwd}");
    let t = Instant::now();
    for _ in 0..n {
        std::hint::black_box(net.forward(&pos, [&w, &bl]));
    }
    println!("forward        {:>7.2} us", t.elapsed().as_secs_f64() * 1e6 / n as f64);
}
