"""End-to-end reference vs checked C++ filter calls; no real-time claim."""
from pathlib import Path
import platform
import numpy as np
import time
from humanoid_wbc.estimation.eskf import ESKF
from humanoid_wbc.estimation.cpp_eskf import CppESKF
from humanoid_wbc.telemetry.files import write_json


def main():
    feet=np.array([[0,.1,-.75],[0,-.1,-.75]])
    results={}
    for name,cls in (('python',ESKF),('cpp_checked_ffi',CppESKF)):
        f=cls([0,0,.79],np.eye(3),feet)
        prediction=[];correction=[]
        for i in range(2500):
            start=time.perf_counter_ns();f.propagate([0,0,0],[0,0,9.81],.002);end=time.perf_counter_ns()
            if i>=500:prediction.append(end-start)
            start=time.perf_counter_ns();f.correct_contact(feet[i%2],i%2);end=time.perf_counter_ns()
            if i>=500:correction.append(end-start)
        results[name]=dict(predict_us_p50_p95_p99=(np.percentile(prediction,[50,95,99])/1000).tolist(),
                           correct_us_p50_p95_p99=(np.percentile(correction,[50,95,99])/1000).tolist(),calls=2000)
    payload=dict(platform=platform.platform(),measurements=results,scope='Checked Python-call boundaries; includes packing/FFI for C++; 500 warmup iterations')
    write_json(Path('artifacts/m8/cpp_benchmark.json'),payload);print(payload)
if __name__=='__main__':main()
