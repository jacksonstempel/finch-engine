//! Runtime CPU feature detection and the --isa override (to force a code path, e.g. scalar or AVX2 on an AVX-512
//! machine, for testing every path on one node).

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Isa {
    Scalar,
    Neon,       // ARM64 NEON + FMA (Apple Silicon M1 and 64-bit ARMv8)
    NeonDot,    // and ARMv8.2 DotProd (sdot: Apple Silicon M1, AWS Graviton2, Snapdragon)
    NeonI8mm,   // and ARMv8.6 I8MM (smmla/usmmla: Apple Silicon M2..M4, AWS Graviton3/4, Neoverse V1/V2/N2)
    Avx2,       // AVX2 + FMA + F16C
    Avx2Vnni,   // and AVX-VNNI (VEX vpdpwssd: Intel Alder Lake and later client processors)
    Avx512,     // AVX-512 F/BW/VL
    Avx512Vnni, // and AVX-512 VNNI (Ice Lake and later, AMD Zen 4 and later)
}

impl Isa {
    pub const ALL: [Isa; 8] = [
        Isa::Scalar, Isa::Neon, Isa::NeonDot, Isa::NeonI8mm,
        Isa::Avx2, Isa::Avx2Vnni, Isa::Avx512, Isa::Avx512Vnni,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Isa::Avx512Vnni => "AVX-512+VNNI",
            Isa::Avx512 => "AVX-512",
            Isa::Avx2Vnni => "AVX2+VNNI",
            Isa::Avx2 => "AVX2",
            Isa::NeonI8mm => "NEON+I8MM",
            Isa::NeonDot => "NEON+DOT",
            Isa::Neon => "NEON",
            Isa::Scalar => "baseline",
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Isa::Scalar => "scalar",
            Isa::Neon => "neon",
            Isa::NeonDot => "neon-dot",
            Isa::NeonI8mm => "neon-i8mm",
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
            Isa::Neon | Isa::NeonDot | Isa::NeonI8mm => false,
            Isa::Avx2 => avx2,
            Isa::Avx2Vnni => avx2 && is_x86_feature_detected!("avxvnni"),
            Isa::Avx512 => avx512,
            Isa::Avx512Vnni => avx512 && is_x86_feature_detected!("avx512vnni"),
        }
    }

    #[cfg(target_arch = "aarch64")]
    pub fn available(self) -> bool {
        let neon = std::arch::is_aarch64_feature_detected!("neon");
        match self {
            Isa::Scalar => true,
            Isa::Neon => neon,
            Isa::NeonDot => neon && std::arch::is_aarch64_feature_detected!("dotprod"),
            Isa::NeonI8mm => neon && std::arch::is_aarch64_feature_detected!("i8mm"),
            _ => false,
        }
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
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
    #[cfg(target_arch = "aarch64")]
    {
        macro_rules! f { ($($x:tt),*) => { $( if std::arch::is_aarch64_feature_detected!($x) { have.push($x); } )* } }
        f!("neon", "fp16", "dotprod", "i8mm", "bf16", "sve");
    }
    have.join(" ")
}
