# Conditional request times

Each timing cell gives first / repeat wall seconds. The guarantee includes all required fallbacks. Point and guaranteed services are priced independently. “Resident” excludes model open/close. The [study description](README.md) gives the pricing equations, logical bytes, hardware and access assumptions.

| Family | Request | Reader | Point, s | Guaranteed, s | Guaranteed, resident teacher, s | Menus referred | Teacher calls for guarantee |
|---|---|---|---:|---:|---:|---:|---:|
| smol135 | single (1) | dense | 1.343 / 1.404 | 1.467 / 1.548 | 1.266 / 1.332 | direct | 1 |
| smol135 | single (1) | native | 0.073 / 0.038 | 1.665 / 1.622 | 1.464 / 1.406 | 1 | 1 |
| smol135 | single (1) | pure | 0.139 / 0.042 | 2.103 / 2.330 | 1.903 / 2.114 | 1 | 1 |
| smol135 | single (1) | mixed | 0.126 / 0.136 | 2.097 / 2.377 | 1.897 / 2.160 | 1 | 1 |
| smol135 | batch (343) | dense | 2.244 / 2.180 | 2.963 / 3.161 | 2.679 / 2.848 | direct | 1 |
| smol135 | batch (343) | native | 0.474 / 0.325 | 17.684 / 14.589 | 17.401 / 14.276 | 66 | 1 |
| smol135 | batch (343) | pure | 0.216 / 0.264 | 44.412 / 43.016 | 44.128 / 42.702 | 37 | 1 |
| smol135 | batch (343) | mixed | 0.930 / 0.554 | 40.867 / 43.240 | 40.583 / 42.927 | 13 | 1 |
| qwen05 | single (1) | dense | 4.516 / 4.753 | 8.486 / 8.170 | 7.706 / 7.388 | direct | 1 |
| qwen05 | single (1) | native | 0.226 / 0.326 | 2.769 / 4.686 | 2.769 / 4.686 | 0 | 0 |
| qwen05 | single (1) | pure | 0.135 / 0.079 | 6.495 / 6.453 | 6.495 / 6.453 | 0 | 0 |
| qwen05 | single (1) | mixed | 0.568 / 0.526 | 6.618 / 7.310 | 6.618 / 7.310 | 0 | 0 |
| qwen05 | batch (125) | dense | 6.396 / 3.974 | 21.772 / 11.449 | 20.968 / 10.896 | direct | 1 |
| qwen05 | batch (125) | native | 0.902 / 1.384 | 64.268 / 67.861 | 63.465 / 67.308 | 29 | 1 |
| qwen05 | batch (125) | pure | 0.654 / 0.225 | 113.713 / 79.800 | 113.713 / 79.800 | 0 | 0 |
| qwen05 | batch (125) | mixed | 1.666 / 1.269 | 97.457 / 84.022 | 96.653 / 83.469 | 4 | 1 |
