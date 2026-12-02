# Dataset

This project uses NASA's C-MAPSS FD001 run-to-failure training data.

The expected local file is `train_FD001.txt`, stored at:

```text
data/raw/train_FD001.txt
```

The data file is not included in this repository. It can be obtained from the [NASA Prognostics Center of Excellence data repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/).

The loader expects the original whitespace-delimited FD001 training file with 26 columns: engine unit, cycle, three operating settings, and 21 sensor measurements.
