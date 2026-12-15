//! Check and inspect Seismic modules with the production checker and compiler.

mod inspect;

use seismic::source::checked_modules;
use std::path::PathBuf;
use std::process::ExitCode;

const USAGE: &str = "usage:
  seismic check <file|dir>...
  seismic entries <file|dir>...
  seismic inspect <file|dir>... --entry <name> [--profile <path.json> | --backend <cuda|metal|vulkan|cpu>] [--dims K=V,...] [--elems K=V,...] [--consts K=V,...] [--optional K=true|false,...] [--batch-m <N>] [--exact] [--admit-i8] [--explain] [--dump-isa] [--json]
  seismic inspect dump-profile [--backend <cuda|metal|vulkan|cpu>] [-o <path.json>]
  seismic inspect diff <before.json> <after.json>

`check` parses and semantically checks each source module.
`entries` prints each checked entry signature.
`inspect` runs the production Seismic compiler and prints a local X-ray report or JSON diff.";

fn main() -> ExitCode {
    seismic::threads::main("seismic", start)
}

fn start() -> ExitCode {
    let mut arguments = std::env::args().skip(1);
    let Some(command) = arguments.next() else {
        eprintln!("{USAGE}");
        return ExitCode::from(2);
    };
    if matches!(command.as_str(), "help" | "--help" | "-h") {
        println!("{USAGE}");
        return ExitCode::SUCCESS;
    }

    if command == "inspect" {
        return match inspect::run(arguments.collect()) {
            Ok(()) => ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("{error}");
                ExitCode::from(1)
            }
        };
    }

    let mut paths = Vec::new();
    for argument in arguments {
        if argument.starts_with('-') {
            eprintln!("unknown option `{argument}`\n{USAGE}");
            return ExitCode::from(2);
        } else {
            paths.push(PathBuf::from(argument));
        }
    }

    if !matches!(command.as_str(), "check" | "entries") {
        eprintln!("unknown command `{command}`\n{USAGE}");
        return ExitCode::from(2);
    }
    let modules = match checked_modules(&paths) {
        Ok(modules) => modules,
        Err(error) => {
            eprintln!("{error}");
            return ExitCode::from(1);
        }
    };
    if command == "check" {
        let count: usize = modules
            .iter()
            .map(|module| module.checked().entries().len())
            .sum();
        println!("checked {count} exported entries");
    } else {
        for source in modules {
            println!("{}", source.path().display());
            let module = source.checked();
            for entry in module.entries().values() {
                // Use the checked source span so tuple structure, ownership,
                // exact scopes and shape predicates survive intact.
                let decl = entry.decl();
                let signature =
                    &module.source()[decl.span.start as usize..decl.body.span.start as usize];
                println!("{}", signature.trim());
            }
        }
    }
    ExitCode::SUCCESS
}
