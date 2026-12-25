"""Measure checked Python vs checked ctypes calls, plus native-only core timing."""
from pathlib import Path
import json
import platform
import subprocess
import time
import numpy as np
from humanoid_wbc.control.cpp_backend import CppBackend
from humanoid_wbc.control.lipm import cop_command
from humanoid_wbc.simulation.model import ROOT

def main():
    native=CppBackend();state=np.array([.01,.02]);gain=np.array([[-4.,-1.2]]);bounds=np.array([-.12,.12])
    timings={}
    for label,call in [('python_checked',cop_command),('cpp_ctypes_checked',native.cop_command)]:
        for _ in range(1000):call(state,0.,gain,bounds)
        samples=[];checksum=0.
        for _ in range(10000):
            start=time.perf_counter_ns();command,_=call(state,0.,gain,bounds)
            samples.append(time.perf_counter_ns()-start);checksum+=command
        timings[label]={'calls':len(samples),'p50_p95_p99_ns':np.percentile(samples,[50,95,99]).tolist(),'checksum':checksum}
    timings['native_only']=json.loads(subprocess.check_output([str(ROOT/'build/wbc_core_benchmark')],text=True))
    result={'platform':platform.platform(),'python':platform.python_version(),'timings':timings,
            'limitations':'Microbenchmark; checked FFI includes conversion/validation overhead. Native mean is a different measurement; no hard real-time guarantee.'}
    path=Path('artifacts/m7/benchmark.json');path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
