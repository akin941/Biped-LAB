# WP6-18: which range-sensor layout? (env: cloud, kinematic stand-in)

Kinematic stand-in with yaw drift 0.06 rad/s and stop sway (0.6 / 0.1 rad/s), odometry (gain 0.9,
gyro bias 0.005 rad/s), navigator unchanged. Random courses seeds 0–99; tours = 3 legs, 4 s stops,
hold-still 0.5:0.5, seeds 0–49; fixed courses = square / obstacle / doorway / crossing × yaw drift ±0.06.
`pred` = `NavLimits.predict_s` 1.0 (WP6-14, not the default). Not walking evidence.

| layout (`--sensor`) | static | 1 mover | 2 movers | fixed (8) | tours (50) |
|---|---|---|---|---|---|
| tof3: 3 × VL53L0X ±30° (current BOM) | 99 | 92 | 81 | 8 | 47 |
| tof5: 5 × VL53L0X ±60° / ±30° / 0° | 96 | **96** | **91** | 7 (doorway +0.06 fails) | 43 (timeouts) |
| mz1: 1 × VL53L5CX (8 columns, 45°) | 90 | 65 | 63 | – | – |
| mz2: 2 × VL53L5CX at ±22.5° (90°) | **100** | 89 | 76 | 8 | **49** |
| mz2 + pred | 99 | 91 | 83 | – | – |
| lidar: 360° 2D lidar, 2° beams, 4 m | 97 | 92 | 83 | 8 | **49** |
| lidar + pred | 97 | 93 | 88 | – | – |

Reading: moving boxes cross the path from the side, so what helps is seeing to the side early.
tof5's ±60° cones lift 2 movers from 81 to 91, but cost the static benchmark (3 timeouts), the
doorway (one of two drifts) and tours (7 timeouts): the navigator was tuned on 3 cones and needs
retuning for 5. The lidar alone does not help moving boxes (the navigator only looks at its path
corridor); with prediction it reaches 88. mz2 is the best static / tour sensor but not for movers.

Cost and weight (2026-12-21/22, Turkish shops, nothing bought):

| part | each | price | stock |
|---|---|---|---|
| VL53L0X module (tof3 → tof5 = +2) | ~1–2 g | direnc.net 123.74 TL incl. VAT; motorobit TOF0200C 472.50 TL incl. VAT | direnc sold out; motorobit in stock |
| VL53L5CX carrier (mz2 = 2) | ~0.5 g (Pololu 3417) | Pololu US$24.95 (import); not found in Turkish hobby shops (chip at Farnell / Özdisan) | import only |
| RPLIDAR C1 (lidar) | 110 g | robotistan 4,049.79 TL incl. VAT (discounted); direnc.net 6,427.35 TL incl. VAT | both out of stock |
| LD06 / LD19 class | ~42 g | no Turkish listing found | – |

The lidar adds 110 g to a 1.17 kg robot (+9 %), high up: torque margins and the policy would have to
be re-checked (retraining likely). Two extra VL53L0X add a few grams and under 1,000 TL.

**Superseded in part by MAC-73** (mac-m5, walking policy, tof5 at ±50° / ±25° / 0°): 2 movers 26 / 40 against tof3's
25 / 40, static 39 against 40. The stand-in's gain on moving boxes mostly does not carry over, so tof5 is no
clear upgrade. Keeping 3 × VL53L0X stands.

Recommendation (before MAC-73): keep 3 × VL53L0X in the BOM for now; the cheapest upgrade with the biggest effect on
moving obstacles is 2 more VL53L0X at ±60° (tof5), once the navigator is retuned for 5 cones (next
item, WP6-19). The lidar is not worth its weight and price for this robot.

Sources: https://www.direnc.net/tof-arduino-mesafe-sensoru-modulu-cjmcu-530-vl53l0x-en ,
https://www.motorobit.com/tof0200c-vl53l0x-2m-distance-sensor-module , https://www.pololu.com/product/3417 ,
https://www.robotistan.com/slamtec-c1-lazer-tarayici ,
https://www.direnc.net/rplidar-c1-dtof-lidar-360-lazer-mesafe-tarayici-12m-ip54

## WP6-19: tof5 retuned (env: cloud, kinematic)

Moving the side cones from ±60° / ±30° to ±50° / ±25° (navigator unchanged) fixed tof5's static timeouts, the doorway
and the tour timeouts on the tuning set (seeds 0–49, tours 0–24). Checked on courses it was not tuned on:

| unseen set | tof3 | tof5 (±50° / ±25° / 0°) |
|---|---|---|
| static, seeds 100–199 | 99 | 97 (2 odometry misses within 0.05 m of the bar, 1 timeout) |
| 1 mover, seeds 100–199 | 92 | 95 |
| 2 movers, seeds 100–199 | 85 | **95** |
| tours, seeds 50–99 | 49 | 49 |
| fixed courses (8 runs) | 8 | 8 |
