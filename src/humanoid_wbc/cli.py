"""Small reproducible, headless-first command line interface."""
import argparse
import json
from pathlib import Path
from .simulation.model import load_model, metadata, smoke


def main() -> None:
    parser = argparse.ArgumentParser(prog="humanoid-wbc")
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect", help="Print model and actuator metadata")
    inspect.add_argument("--output", type=Path)
    smoke_parser = commands.add_parser("smoke", help="Run a finite-state simulation check")
    smoke_parser.add_argument("--steps", type=int, default=1000)
    smoke_parser.add_argument("--output", type=Path)
    demo = commands.add_parser("demo", help="Run a measured headless experiment")
    demo.add_argument("--task", required=True, choices=["fixed-base-reach", "joint-pd", "lipm", "stand", "reach", "baseball", "grip", "tee"])
    demo.add_argument("--output", type=Path)
    demo.add_argument("--config", type=Path)
    demo.add_argument("--backend", choices=["python","cpp"], default="python")
    demo.add_argument("--estimator", choices=["oracle","imu","eskf"], default="oracle")
    demo.add_argument("--estimator-config", type=Path)
    benchmark = commands.add_parser("benchmark")
    benchmark.add_argument("--scenario", choices=["push-recovery","estimation","balance","motion","disturbance","tracking"], required=True)
    benchmark.add_argument("--seed", type=int, default=0)
    benchmark.add_argument("--config", type=Path)
    benchmark.add_argument("--seeds", type=int)
    benchmark.add_argument("--backend", choices=["python","cpp"], default="python")
    benchmark.add_argument("--output", type=Path, default=Path("artifacts/m6"))
    args = parser.parse_args()
    if args.command == "benchmark":
        if args.scenario in ("balance","motion","disturbance","tracking"):
            if args.config or args.backend != "python":
                parser.error("This benchmark uses its standard Python configuration")
            if args.scenario == "tracking":
                from .tasks.tracking import benchmark as evaluate
                default = Path("artifacts/m16")
            elif args.scenario == "disturbance":
                from .tasks.disturbance import benchmark as evaluate
                default = Path("artifacts/m11")
            elif args.scenario == "motion":
                from .tasks.motion import benchmark as evaluate
                default = Path("artifacts/m10")
            else:
                from .tasks.balance import benchmark as evaluate
                default = Path("artifacts/m9")
            output = args.output if args.output != Path("artifacts/m6") else default
            print(json.dumps(evaluate(output, 5 if args.seeds is None else args.seeds, args.seed), indent=2))
            return
        if args.scenario == "estimation":
            from .tasks.estimation import benchmark as evaluate
            output = args.output if args.output != Path("artifacts/m6") else Path("artifacts/m8/benchmark")
            print(json.dumps(evaluate(output, args.config, args.seeds, args.seed, args.backend), indent=2))
            return
        if args.seeds is not None or args.backend != "python":
            parser.error("push-recovery uses its YAML config instead of --seeds/--backend")
        from .tasks.push_recovery import run
        print(json.dumps(run(args.output, args.config, args.seed), indent=2))
        return
    if args.command == "demo":
        if args.estimator != "oracle" or args.estimator_config is not None:
            if args.task not in ("stand", "reach"):
                parser.error("Estimated feedback is available for stand/reach")
            from .tasks.estimation import run_trial
            output = args.output or Path("artifacts/m8") / f"{args.task}_{args.estimator}_{args.backend}"
            result = run_trial(output, mode=args.estimator, task=args.task, config=args.estimator_config, backend=args.backend)
            print(json.dumps(result, indent=2))
            if not result["passed"]:
                raise SystemExit(1)
            return
        if args.backend != "python" and args.task != "lipm":
            parser.error("C++ backend is currently supported for the lipm demo only")
        if args.task == "tee":
            from .tasks.batting import run
            default_output = Path("artifacts/m18")
        elif args.task == "grip":
            from .tasks.grip import run
            default_output = Path("artifacts/m17")
        elif args.task == "baseball":
            from .tasks.baseball import run
            default_output = Path("artifacts/m15")
        elif args.task == "fixed-base-reach":
            from .tasks.fixed_base_reach import run
            default_output = Path("artifacts/m1")
        elif args.task == "joint-pd":
            from .tasks.joint_pd import run
            default_output = Path("artifacts/m2/joint_pd")
        elif args.task == "reach":
            from .tasks.reach import run
            default_output = Path("artifacts/m5")
        elif args.task == "stand":
            from .tasks.stand import run
            default_output = Path("artifacts/m4")
        else:
            from .tasks.lipm import run
            default_output = Path("artifacts/m7/lipm_cpp" if args.backend == "cpp" else "artifacts/m2/lipm")
        result = run(args.output or default_output, args.config, backend=args.backend) if args.task == "lipm" else run(args.output or default_output, args.config)
    else:
        result = metadata(load_model()) if args.command == "inspect" else smoke(args.steps)
    payload = json.dumps(result, indent=2, allow_nan=False)
    if args.output and args.command != "demo":
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(payload + "\n")
    print(payload)
    if result.get("passed") is False:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
