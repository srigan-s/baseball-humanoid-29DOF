"""Run with uv run python -m humanoid_wbc.tasks.force_allocation."""
from pathlib import Path
import numpy as np
from ..control.force_allocator import ForceAllocator,foot_corners
from ..telemetry.files import write_json,write_csv,pyplot

def main():
    out=Path("artifacts/m3");results=[];plt=pyplot()
    fig,ax=plt.subplots(figsize=(8,4),layout="constrained")
    for name,com,wrench in [("symmetric",[0,0,.75],[0,0,343.35,0,0,0]),
                            ("shifted",[0,.04,.75],[0,0,343.35,0,0,0]),
                            ("infeasible",[0,0,.75],[1000,0,343.35,0,0,0])]:
        result=ForceAllocator(foot_corners(),com).solve(wrench)
        results.append(dict(name=name,status=result.status,residual=result.residual,
                            forces=None if result.forces is None else result.forces.tolist()))
        if result.forces is not None:
            write_csv(out/(name+".csv"),["fx_N","fy_N","fz_N"],result.forces)
            ax.plot(range(8),result.forces[:,2],"o-",label=name)
    passed=all(r["status"]=="solved" for r in results[:2]) and results[2]["forces"] is None
    write_json(out/"summary.json",dict(passed=passed,trials=results))
    ax.set(xlabel="Contact corner (0–3 left, 4–7 right)",ylabel="Normal force (N)",title="Static two-foot load sharing")
    ax.legend();fig.savefig(out/"allocation.png",dpi=160);plt.close(fig)
    print(results)
    if not passed:raise SystemExit(1)
if __name__=="__main__":main()
