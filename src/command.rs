use crate::{
    diagnostic::{AppError, Result},
    input::{DEFAULT_INPUT_LINE_MAX_BYTES, validate_input_line},
    time::{ParsedServer, ServerTimeSession},
};
cfg_select! {
    target_arch = "x86_64" => {
        use crate::{
            FILE_NAME,
            batch::regenerate_with_count,
            file_output::OutputFile,
            hardware_rng::HardwareRng,
            input::{BATCH_COUNT_INPUT_MAX_BYTES, parse_regular_f64, validate_batch_count, validate_ladder_csv},
            ladder::{MAX_LADDER_INPUT_BYTES, write_ladder_results},
            random_number::{FLOAT_INPUT_ERROR, MIN_ALLOWED_INTEGER_VALUE, generate_random_float, generate_random_integer},
        };
        use std::{io::Write, path::Path};
    }
    _ => {}
}
use core::{fmt::Display, time::Duration};
use std::{
    ffi::{OsStr, OsString},
    io,
};
pub(super) enum CliCommand {
    #[cfg(target_arch = "x86_64")]
    Generate {
        count: usize,
    },
    #[cfg(target_arch = "x86_64")]
    Ladder {
        players: String,
        results: String,
    },
    #[cfg(target_arch = "x86_64")]
    RandomFloat {
        max: f64,
        min: f64,
    },
    #[cfg(target_arch = "x86_64")]
    RandomInteger {
        max: i64,
        min: i64,
    },
    TimeObserve {
        host: ParsedServer,
        seconds: u64,
    },
}
impl CliCommand {
    fn arg_text<'input>(arg: &'input OsStr, label: &str, max_bytes: usize) -> Result<&'input str> {
        let text = arg
            .to_str()
            .ok_or_else(|| AppError::message(format!("{label} 값은 유효한 Unicode여야 합니다.")))?;
        validate_input_line(text, max_bytes).map_err(Into::into)
    }
    pub(super) fn execute(self) -> Result<()> {
        let mut out = io::stdout().lock();
        let mut err = io::stderr();
        match self {
            #[cfg(target_arch = "x86_64")]
            Self::Generate { count } => Self::run_with_rng(&mut err, &mut |rng| {
                let mut output_file = OutputFile::try_from(Path::new(FILE_NAME))?;
                regenerate_with_count(&mut output_file, rng, count, false, &mut out)
            }),
            #[cfg(target_arch = "x86_64")]
            Self::Ladder { players, results } => Self::run_with_rng(&mut err, &mut |rng| {
                write_ladder_results(&players, &results, rng, &mut out)
            }),
            #[cfg(target_arch = "x86_64")]
            Self::RandomFloat { max, min } => Self::run_with_rng(&mut err, &mut |rng| {
                generate_random_float(min, max, &mut out, rng)
            }),
            #[cfg(target_arch = "x86_64")]
            Self::RandomInteger { max, min } => Self::run_with_rng(&mut err, &mut |rng| {
                generate_random_integer(min, max, &mut out, rng)
            }),
            Self::TimeObserve { host, seconds } => ServerTimeSession {
                host,
                scheduled_trigger: None,
                stop_after: Some(Duration::from_secs(seconds)),
            }
            .run_loop(&mut out, &mut err),
        }
    }
    fn invalid_arg(label: &str, source: impl Display) -> AppError {
        AppError::message(format!("{label} 값이 올바르지 않습니다: {source}"))
    }
    #[cfg(target_arch = "x86_64")]
    #[inline(never)]
    fn run_with_rng(
        err: &mut dyn Write,
        run: &mut dyn FnMut(&HardwareRng) -> Result<()>,
    ) -> Result<()> {
        let rng = HardwareRng::new();
        let notice = rng
            .initial_source_notice()
            .ok_or("RDSEED·RDRAND를 지원하지 않는 CPU입니다.")?;
        writeln!(err, "{notice}")?;
        run(&rng)?;
        rng.write_rdseed_fallback_notice(err)
    }
}
impl<I> TryFrom<(OsString, I)> for CliCommand
where
    I: Iterator<Item = OsString>,
{
    type Error = AppError;
    fn try_from((raw_command, mut args): (OsString, I)) -> Result<Self> {
        let take_two = |iter: &mut I, usage: &str| -> Result<(OsString, OsString)> {
            match (iter.next(), iter.next(), iter.next()) {
                (Some(first), Some(second), None) => Ok((first, second)),
                _ => Err(AppError::message(format!("사용법: srg {usage}"))),
            }
        };
        match raw_command
            .to_str()
            .ok_or("명령 이름은 유효한 Unicode여야 합니다.")?
        {
            #[cfg(target_arch = "x86_64")]
            "generate" => {
                let (Some(count_arg), None) = (args.next(), args.next()) else {
                    return Err("사용법: srg generate <count>".into());
                };
                let count = validate_batch_count(
                    Self::arg_text(&count_arg, "count", BATCH_COUNT_INPUT_MAX_BYTES)?
                        .parse::<usize>()
                        .map_err(|src| Self::invalid_arg("count", src))?,
                )
                .map_err(AppError::message)?;
                Ok(Self::Generate { count })
            }
            #[cfg(target_arch = "x86_64")]
            "ladder" => {
                let (players_arg, results_arg) =
                    take_two(&mut args, "ladder <players-csv> <results-csv>")?;
                let players = Self::arg_text(&players_arg, "players-csv", MAX_LADDER_INPUT_BYTES)?;
                let results = Self::arg_text(&results_arg, "results-csv", MAX_LADDER_INPUT_BYTES)?;
                let player_count = validate_ladder_csv(players, None).map_err(AppError::message)?;
                validate_ladder_csv(results, Some(player_count)).map_err(AppError::message)?;
                Ok(Self::Ladder {
                    players: players.to_owned(),
                    results: results.to_owned(),
                })
            }
            #[cfg(target_arch = "x86_64")]
            "random-float" => {
                let (min_arg, max_arg) = take_two(&mut args, "random-float <min> <max>")?;
                let min_raw = Self::arg_text(&min_arg, "min", DEFAULT_INPUT_LINE_MAX_BYTES)?;
                let max_raw = Self::arg_text(&max_arg, "max", DEFAULT_INPUT_LINE_MAX_BYTES)?;
                let min = parse_regular_f64(min_raw).ok_or(FLOAT_INPUT_ERROR)?;
                let max = parse_regular_f64(max_raw).ok_or(FLOAT_INPUT_ERROR)?;
                (max >= min).ok_or("최댓값은 최솟값보다 크거나 같아야 합니다.")?;
                (max - min)
                    .is_finite()
                    .ok_or("실수 범위가 너무 커서 안전하게 계산할 수 없습니다.")?;
                Ok(Self::RandomFloat { max, min })
            }
            #[cfg(target_arch = "x86_64")]
            "random-integer" => {
                let (min_arg, max_arg) = take_two(&mut args, "random-integer <min> <max>")?;
                let min = Self::arg_text(&min_arg, "min", DEFAULT_INPUT_LINE_MAX_BYTES)?
                    .parse::<i64>()
                    .map_err(|src| Self::invalid_arg("min", src))?;
                let max = Self::arg_text(&max_arg, "max", DEFAULT_INPUT_LINE_MAX_BYTES)?
                    .parse::<i64>()
                    .map_err(|src| Self::invalid_arg("max", src))?;
                (min >= MIN_ALLOWED_INTEGER_VALUE).ok_or_else(|| {
                    format!("최솟값은 {MIN_ALLOWED_INTEGER_VALUE} 이상이어야 합니다.")
                })?;
                (max >= min).ok_or("최댓값은 최솟값보다 크거나 같아야 합니다.")?;
                Ok(Self::RandomInteger { max, min })
            }
            #[cfg(not(target_arch = "x86_64"))]
            "generate" | "ladder" | "random-float" | "random-integer" => {
                Err("이 명령은 x86_64의 RDSEED/RDRAND 지원 환경에서만 사용할 수 있습니다.".into())
            }
            "time-observe" => {
                let (host_arg, seconds_arg) = take_two(&mut args, "time-observe <host> <seconds>")?;
                let host = Self::arg_text(&host_arg, "host", DEFAULT_INPUT_LINE_MAX_BYTES)?
                    .parse::<ParsedServer>()
                    .map_err(|src| Self::invalid_arg("host", src))?;
                let seconds =
                    Self::arg_text(&seconds_arg, "seconds", DEFAULT_INPUT_LINE_MAX_BYTES)?
                        .parse::<u64>()
                        .map_err(|src| Self::invalid_arg("seconds", src))?;
                (1..=60)
                    .contains(&seconds)
                    .ok_or("seconds는 1~60 범위여야 합니다.")?;
                Ok(Self::TimeObserve { host, seconds })
            }
            _ => Err(AppError::message(format!(
                "알 수 없는 옵션: {}",
                raw_command.display()
            ))),
        }
    }
}
