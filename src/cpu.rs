//! Runtime CPU feature detection and the --isa override (to force a code path, e.g. scalar or AVX2 on an AVX-512
//! machine, for testing every path on one node).

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Isa {
    Scalar,
    Avx2,       // AVX2 + FMA + F16C
    Avx2Vnni,   // and AVX-VNNI (VEX vpdpwssd: Intel Alder Lake and later client processors)
    Avx512,     // AVX-512 F/BW/VL
    Avx512Vnni, // and AVX-512 VNNI (Ice Lake and later, AMD Zen 4 and later)
}

impl Isa {
    pub const ALL: [Isa; 5] = [Isa::Scalar, Isa::Avx2, Isa::Avx2Vnni, Isa::Avx512, Isa::Avx512Vnni];

    pub fn name(self) -> &'static str {
        match self {
            Isa::Scalar => "scalar",
            Isa::Avx2 => "avx2",
            Isa::Avx2Vnni => "avx2vnni",
            Isa::Avx512 => "avx512",
            Isa::Avx512Vnni => "avx512vnni",
        }
    }

    /// Whether this CPU can run the instruction set.
    #[cfg(target_arch = "x86_64")]
    pub fn available(self) -> bool {
        let avx2 = is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") && is_x86_feature_detected!("f16c");
        let avx512 = avx2 && is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw")
            && is_x86_feature_detected!("avx512vl");
        match self {
            Isa::Scalar => true,
            Isa::Avx2 => avx2,
            Isa::Avx2Vnni => avx2 && is_x86_feature_detected!("avxvnni"),
            Isa::Avx512 => avx512,
            Isa::Avx512Vnni => avx512 && is_x86_feature_detected!("avx512vnni"),
        }
    }

    #[cfg(not(target_arch = "x86_64"))]
    pub fn available(self) -> bool {
        self == Isa::Scalar
    }

    /// "auto" picks the best available; a named ISA is refused if this CPU lacks it.
    pub fn select(name: &str) -> Result<Isa, String> {
        let best = *Isa::ALL.iter().filter(|i| i.available()).max().unwrap();
        if name == "auto" {
            return Ok(best);
        }
        let names: Vec<&str> = Isa::ALL.iter().map(|i| i.name()).collect();
        let want = *Isa::ALL.iter().find(|i| i.name() == name)
            .ok_or_else(|| format!("unknown --isa {name} (auto, {})", names.join(", ")))?;
        if !want.available() {
            return Err(format!("--isa {name}: not supported by this CPU (best: {})", best.name()));
        }
        Ok(want)
    }
}

pub fn describe() -> String {
    let mut have = Vec::new();
    #[cfg(target_arch = "x86_64")]
    {
        macro_rules! f { ($($x:tt),*) => { $( if is_x86_feature_detected!($x) { have.push($x); } )* } }
        f!("sse4.2", "avx", "avx2", "fma", "f16c", "avx512f", "avx512bw", "avx512vl", "avx512vnni", "avx512bf16",
           "avx512fp16", "avxvnni");
    }
    have.join(" ")
}
