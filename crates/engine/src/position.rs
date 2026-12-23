
use crate::geometry::Geometry;
use crate::movegen::Move;
use crate::rules::Rules;
use std::marker::PhantomData;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum Side {
    White = 0,
    Black = 1,
}

impl Side {
    #[inline(always)]
    pub fn other(self) -> Side {
        match self {
            Side::White => Side::Black,
            Side::Black => Side::White,
        }
    }
}

const fn splitmix(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

const fn gen_zobrist() -> [[u64; 64]; 4] {
    let mut t = [[0u64; 64]; 4];
    let mut s = 0x1234_5678_9ABC_DEF0u64;
    let mut p = 0;
    while p < 4 {
        let mut i = 0;
        while i < 64 {
            s = splitmix(s);
            t[p][i] = s;
            i += 1;
        }
        p += 1;
    }
    t
}

pub static ZOBRIST: [[u64; 64]; 4] = gen_zobrist();
pub const SIDE_KEY: u64 = splitmix(0xDEAD_BEEF_CAFE_F00D);

pub struct Position<R: Rules> {
    pub white: u64,
    pub black: u64,
    pub kings: u64,
    pub side: Side,
    pub hash: u64,
    pub ext: u32,
    _r: PhantomData<R>,
}

pub type KingSeries = Option<(u32, u8)>;

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct FrisianState {
    pub series: [KingSeries; 2],
    pub seven: Option<(Side, u8)>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FrisianEnd {
    Loss,
    SevenMoves,
    OneKingEach,
}

const EXT_SALT: u64 = 0xF815_1A4E_7E57_5EED;

#[inline(always)]
pub fn ext_key(e: u32) -> u64 {
    if e == 0 {
        0
    } else {
        splitmix(e as u64 ^ EXT_SALT)
    }
}

impl FrisianState {
    pub fn pack(&self) -> u32 {
        let mut e = 0u32;
        for (i, s) in self.series.iter().enumerate() {
            if let Some((sq, n)) = *s {
                e |= ((sq & 63) | ((n as u32 & 3) << 6)) << (8 * i);
            }
        }
        if let Some((side, n)) = self.seven {
            e |= ((n.min(15) as u32) << 16) | ((side == Side::Black) as u32) << 20 | 1 << 21;
        }
        e
    }
    pub fn unpack(e: u32) -> Self {
        let mut st = FrisianState::default();
        for i in 0..2 {
            let x = (e >> (8 * i)) & 0xFF;
            let n = (x >> 6) as u8;
            if n != 0 {
                st.series[i] = Some((x & 63, n));
            }
        }
        if e >> 21 & 1 != 0 {
            st.seven = Some((if e >> 20 & 1 != 0 { Side::Black } else { Side::White }, ((e >> 16) & 15) as u8));
        }
        st
    }
}

#[inline]
fn two_kings_vs_one(white: u64, black: u64, kings: u64) -> Option<Side> {
    if (white | black) & !kings != 0 {
        return None;
    }
    match (white.count_ones(), black.count_ones()) {
        (2, 1) => Some(Side::White),
        (1, 2) => Some(Side::Black),
        _ => None,
    }
}

fn normalize_ext(e: u32, white: u64, black: u64, kings: u64) -> u32 {
    let mut st = FrisianState::unpack(e);
    for (i, own) in [white, black].into_iter().enumerate() {
        if let Some((sq, n)) = st.series[i] {
            if own & !kings == 0 || (own & kings) >> sq & 1 == 0 || n == 0 {
                st.series[i] = None;
            }
        }
    }
    if st.seven.is_none() {
        st.seven = two_kings_vs_one(white, black, kings).map(|s| (s, 0));
    }
    st.pack()
}

impl<R: Rules> Clone for Position<R> {
    #[inline(always)]
    fn clone(&self) -> Self {
        *self
    }
}
impl<R: Rules> Copy for Position<R> {}
impl<R: Rules> PartialEq for Position<R> {
    fn eq(&self, o: &Self) -> bool {
        self.white == o.white && self.black == o.black && self.kings == o.kings && self.side == o.side && self.ext == o.ext
    }
}
impl<R: Rules> Eq for Position<R> {}
impl<R: Rules> std::fmt::Debug for Position<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.to_dfen())
    }
}

type G<R> = <R as Rules>::Geo;

impl<R: Rules> Position<R> {
    pub fn new(white: u64, black: u64, kings: u64, side: Side) -> Self {
        Self::with_ext(white, black, kings, side, 0)
    }

    pub fn with_ext(white: u64, black: u64, kings: u64, side: Side, ext: u32) -> Self {
        let ext = if R::FRISIAN { normalize_ext(ext, white, black, kings) } else { 0 };
        let mut p = Position { white, black, kings, side, hash: 0, ext, _r: PhantomData };
        p.hash = p.compute_hash();
        p
    }

    #[inline]
    pub fn frisian_state(&self) -> FrisianState {
        FrisianState::unpack(self.ext)
    }

    #[inline(always)]
    pub fn blocked_king(&self) -> u64 {
        if !R::FRISIAN {
            return 0;
        }
        let x = (self.ext >> (8 * self.side as u32)) & 0xFF;
        if x >> 6 >= 3 {
            1u64 << (x & 63)
        } else {
            0
        }
    }

    pub fn frisian_end(&self, has_moves: bool, has_capture: bool) -> Option<FrisianEnd> {
        if !R::FRISIAN {
            return None;
        }
        if !has_moves {
            return Some(FrisianEnd::Loss);
        }
        if let Some((x, n)) = self.frisian_state().seven {
            if n >= 7 && x == self.side {
                return Some(FrisianEnd::SevenMoves);
            }
        }
        if (self.white | self.black) & !self.kings == 0 && self.white.count_ones() == 1 && self.black.count_ones() == 1 {
            if has_capture {
                return None;
            }
            let num = |b: u64| Self::square_number(b.trailing_zeros());
            let (a, b) = (num(self.white), num(self.black));
            if (a == 5 && b == 46) || (a == 46 && b == 5) {
                return Some(FrisianEnd::Loss);
            }
            return Some(FrisianEnd::OneKingEach);
        }
        None
    }

    #[inline(always)]
    pub fn frisian_end_possible(&self) -> bool {
        R::FRISIAN
            && (self.ext >> 21 & 1 != 0
                || ((self.white | self.black) & !self.kings == 0 && self.white.count_ones() == 1 && self.black.count_ones() == 1))
    }

    pub fn square_number(bit: u32) -> u32 {
        let n = G::<R>::N;
        let (r, f) = G::<R>::coords(bit);
        ((n - 1 - r) * (n / 2) + f / 2 + 1) as u32
    }

    pub fn bit_of_square_number(num: u32) -> Option<u32> {
        let n = G::<R>::N;
        if num == 0 || num as usize > n * n / 2 {
            return None;
        }
        let k = num as usize - 1;
        let r = n - 1 - k / (n / 2);
        let f = 2 * (k % (n / 2)) + r % 2;
        G::<R>::bit(r, f)
    }

    #[inline]
    fn next_ext(&self, mv: &Move, white: u64, black: u64, kings: u64) -> u32 {
        let s = self.side;
        let (own2, opp2) = match s {
            Side::White => (white, black),
            Side::Black => (black, white),
        };
        let st = self.frisian_state();
        let mut nx = FrisianState::default();
        let si = s as usize;
        let was_king = self.kings >> mv.from & 1 != 0;
        if !mv.is_capture() && was_king && own2 & !kings != 0 {
            let n = match st.series[si] {
                Some((sq, n)) if sq == mv.from as u32 => n + 1,
                _ => 1,
            };
            nx.series[si] = Some((mv.to as u32, n.min(3)));
        }
        let oi = 1 - si;
        if let Some((sq, n)) = st.series[oi] {
            if opp2 & !kings != 0 && (opp2 & kings) >> sq & 1 != 0 {
                nx.series[oi] = Some((sq, n));
            }
        }
        nx.seven = match st.seven {
            Some((x, n)) => Some((x, if x == s { (n + 1).min(15) } else { n })),
            None => two_kings_vs_one(white, black, kings).map(|x| (x, 0)),
        };
        nx.pack()
    }

    pub fn start() -> Self {
        Self::from_dfen(R::START_DFEN).expect("START_DFEN valid")
    }

    #[inline(always)]
    pub fn occ(&self) -> u64 {
        self.white | self.black
    }

    #[inline(always)]
    pub fn own(&self) -> u64 {
        match self.side {
            Side::White => self.white,
            Side::Black => self.black,
        }
    }

    #[inline(always)]
    pub fn opp(&self) -> u64 {
        match self.side {
            Side::White => self.black,
            Side::Black => self.white,
        }
    }

    pub fn compute_hash(&self) -> u64 {
        let mut h = if self.side == Side::Black { SIDE_KEY } else { 0 };
        h ^= ext_key(self.ext);
        for (bb, base) in [(self.white, 0usize), (self.black, 2usize)] {
            let mut x = bb;
            while x != 0 {
                let b = x.trailing_zeros() as usize;
                x &= x - 1;
                let k = ((self.kings >> b) & 1) as usize;
                h ^= ZOBRIST[base + k][b];
            }
        }
        h
    }

    #[inline(always)]
    pub fn hash_after(&self, mv: &Move) -> u64 {
        if R::FRISIAN {
            return self.make(mv).hash;
        }
        let was_king = self.kings & (1u64 << mv.from) != 0;
        let now_king = was_king || mv.promo;
        let (cbase, obase) = match self.side {
            Side::White => (0usize, 2usize),
            Side::Black => (2usize, 0usize),
        };
        let mut h = self.hash ^ SIDE_KEY;
        h ^= ZOBRIST[cbase + was_king as usize][mv.from as usize];
        h ^= ZOBRIST[cbase + now_king as usize][mv.to as usize];
        let mut x = mv.captured;
        while x != 0 {
            let b = x.trailing_zeros() as usize;
            x &= x - 1;
            h ^= ZOBRIST[obase + ((self.kings >> b) & 1) as usize][b];
        }
        h
    }

    #[inline]
    pub fn make(&self, mv: &Move) -> Self {
        let from = 1u64 << mv.from;
        let to = 1u64 << mv.to;
        let was_king = self.kings & from != 0;
        let now_king = was_king || mv.promo;
        let (own, opp, cbase, obase) = match self.side {
            Side::White => (self.white, self.black, 0usize, 2usize),
            Side::Black => (self.black, self.white, 2usize, 0usize),
        };
        let mut h = self.hash ^ SIDE_KEY;
        h ^= ZOBRIST[cbase + was_king as usize][mv.from as usize];
        h ^= ZOBRIST[cbase + now_king as usize][mv.to as usize];
        let mut x = mv.captured;
        while x != 0 {
            let b = x.trailing_zeros() as usize;
            x &= x - 1;
            h ^= ZOBRIST[obase + ((self.kings >> b) & 1) as usize][b];
        }
        let new_own = (own & !from) | to;
        let new_opp = opp & !mv.captured;
        let mut kings = self.kings & !(from | mv.captured);
        if now_king {
            kings |= to;
        }
        let (white, black) = match self.side {
            Side::White => (new_own, new_opp),
            Side::Black => (new_opp, new_own),
        };
        let mut ext = 0;
        if R::FRISIAN {
            ext = self.next_ext(mv, white, black, kings);
            h ^= ext_key(self.ext) ^ ext_key(ext);
        }
        Position { white, black, kings, side: self.side.other(), hash: h, ext, _r: PhantomData }
    }

    pub fn check_invariants(&self) -> Result<(), String> {
        if self.white & self.black != 0 {
            return Err("white & black overlap".into());
        }
        if (self.white | self.black) & !G::<R>::VALID != 0 {
            return Err("piece outside VALID".into());
        }
        if self.kings & !(self.white | self.black) != 0 {
            return Err("king without piece".into());
        }
        if self.hash != self.compute_hash() {
            return Err("hash mismatch".into());
        }
        if !R::FRISIAN && self.ext != 0 {
            return Err("ext state outside frisian".into());
        }
        if R::FRISIAN && self.ext != normalize_ext(self.ext, self.white, self.black, self.kings) {
            return Err("frisian state not normalized".into());
        }
        Ok(())
    }

    pub fn parse_square(s: &str) -> Result<u32, String> {
        let b = s.as_bytes();
        if b.len() < 2 || !b[0].is_ascii_lowercase() {
            return Err(format!("bad square '{s}'"));
        }
        let file = (b[0] - b'a') as usize;
        let rank: usize = s[1..].parse().map_err(|_| format!("bad square '{s}'"))?;
        if rank == 0 {
            return Err(format!("bad square '{s}'"));
        }
        G::<R>::bit(rank - 1, file).ok_or_else(|| format!("not a playable square '{s}'"))
    }

    pub fn square_name(bit: u32) -> String {
        let (r, f) = G::<R>::coords(bit);
        format!("{}{}", (b'a' + f as u8) as char, r + 1)
    }

    pub fn from_dfen(s: &str) -> Result<Self, String> {
        let n = G::<R>::N;
        let mut it = s.split_whitespace();
        let side = match it.next() {
            Some("w") => Side::White,
            Some("b") => Side::Black,
            _ => return Err("DFEN: first token must be 'w' or 'b'".into()),
        };
        let rows_s = it.next().ok_or("DFEN: missing rows")?;
        let mut st = FrisianState::default();
        for tok in it {
            if !R::FRISIAN {
                return Err("DFEN: trailing tokens".into());
            }
            let bad = || format!("DFEN: bad state token '{tok}'");
            let (key, val) = tok.split_once('=').ok_or_else(bad)?;
            let (a, b) = val.split_once(':').ok_or_else(bad)?;
            let n: u8 = b.parse().map_err(|_| bad())?;
            match key {
                "tw" | "tb" => {
                    let num: u32 = a.parse().map_err(|_| bad())?;
                    let bit = Self::bit_of_square_number(num).ok_or_else(bad)?;
                    if !(1..=3).contains(&n) {
                        return Err(bad());
                    }
                    st.series[(key == "tb") as usize] = Some((bit, n));
                }
                "s7" => {
                    let side = match a {
                        "w" => Side::White,
                        "b" => Side::Black,
                        _ => return Err(bad()),
                    };
                    if n > 15 {
                        return Err(bad());
                    }
                    st.seven = Some((side, n));
                }
                _ => return Err(bad()),
            }
        }
        let rows: Vec<&str> = rows_s.split('/').collect();
        if rows.len() != n {
            return Err(format!("DFEN: expected {n} rows, got {}", rows.len()));
        }
        let (mut white, mut black, mut kings) = (0u64, 0u64, 0u64);
        for (i, row) in rows.iter().enumerate() {
            let r = n - 1 - i;
            let chars: Vec<char> = row.chars().collect();
            if chars.len() != n {
                return Err(format!("DFEN: row {} has {} cells, expected {n}", r + 1, chars.len()));
            }
            for (f, c) in chars.iter().enumerate() {
                if *c == '.' {
                    continue;
                }
                if !matches!(c, 'w' | 'b' | 'W' | 'B') {
                    return Err(format!("DFEN: bad char '{c}'"));
                }
                let bit = G::<R>::bit(r, f)
                    .ok_or_else(|| format!("DFEN: piece on non-playable square {}{}", (b'a' + f as u8) as char, r + 1))?;
                let m = 1u64 << bit;
                if matches!(c, 'w' | 'W') {
                    white |= m;
                } else {
                    black |= m;
                }
                if c.is_ascii_uppercase() {
                    kings |= m;
                }
            }
        }
        Ok(Self::with_ext(white, black, kings, side, st.pack()))
    }

    pub fn to_dfen(&self) -> String {
        let n = G::<R>::N;
        let mut s = String::with_capacity(n * n + 4);
        s.push_str(if self.side == Side::White { "w " } else { "b " });
        for r in (0..n).rev() {
            for f in 0..n {
                let c = match G::<R>::bit(r, f) {
                    None => '.',
                    Some(b) => {
                        let m = 1u64 << b;
                        let k = self.kings & m != 0;
                        if self.white & m != 0 {
                            if k { 'W' } else { 'w' }
                        } else if self.black & m != 0 {
                            if k { 'B' } else { 'b' }
                        } else {
                            '.'
                        }
                    }
                };
                s.push(c);
            }
            if r > 0 {
                s.push('/');
            }
        }
        if self.ext != 0 {
            let st = self.frisian_state();
            for (i, key) in ["tw", "tb"].iter().enumerate() {
                if let Some((sq, n)) = st.series[i] {
                    s.push_str(&format!(" {key}={}:{n}", Self::square_number(sq)));
                }
            }
            if let Some((side, n)) = st.seven {
                s.push_str(&format!(" s7={}:{n}", if side == Side::White { 'w' } else { 'b' }));
            }
        }
        s
    }
}
