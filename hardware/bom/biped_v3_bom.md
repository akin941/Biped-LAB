# v3 (1.22 m): motors, mass and cost (WP8-01)

**Status: estimate only. No purchase is planned (owner, 2026-12-23: v3 is simulation only).**
Prices read on the web on 2026-12-23 from the cloud; nothing was quoted for us.

## Motors
| Joint (2 each) | Motor | Rated / peak torque | No-load speed | Mass | Price |
|---|---|---|---|---|---|
| Hip roll, hip pitch, knee | RobStride 04 | 35 / 120 N.m | 200 rpm | 1.42 kg | $255 |
| Hip yaw, ankle | RobStride 03 | 20 / 60 N.m | 195 rpm | 0.90 kg | $225 |

- Data: https://github.com/RobStride/Product_Information (2026-07-13) and the maker's torque curves as digitised by
  https://actuatorlist.com/benchmarks . Prices: seeedstudio.com, before shipping and duties.
- RS04 keeps 120 N.m only up to 95 rpm (9.9 rad/s); at 172 rpm about 51 N.m are left. The curves are the maker's own.
- Sources disagree: RS03 mass 880 or 900 g, rated 20 or 21 N.m, price $225 or $249.99; RS04 is rated 40 N.m only on a large
  heat sink. The careful value is used each time.
- Not published: rotor inertia. The model uses an estimate.
- Also looked at: Damiao DM-J10010L (40 / 120 N.m, 200 rpm, 1.37 kg, $327): the same class, dearer.

Static loads (cloud, `bipedlab.design.sizing`): a deep squat needs 15 N.m at the knee, standing on one leg 24 N.m at the hip roll.
The hip roll began with an RS03 (20 N.m continuous). The first walking policy used 81 to 97 % of that all the time (cloud, WP8-02), so
it is an RS04 now: $60 and 1 kg more in all, 35 N.m continuous.

## Mass: 24.1 kg
Motors 12.1, leg structure 5.8, trunk 2.8, battery 2.2, electronics 0.8, head 0.4. All but the motors are estimates. Open designs of
this size, also calculated and not built: 26 kg at 1.11 m (fullyopenhml), 33.6 kg at 1.23 m (thenar-jx1); both have arms.

**With arms (WP8-04, `biped_v3_arms.xml`): 28.2 kg.** Shoulder pitch, shoulder roll and elbow on each side, six RobStride 02
(6 / 17 N.m rated / peak, 0.38 kg, $145 each) and 1.8 kg of estimated structure. The hand is a closed fist: it cannot grip.

## Cost, US dollars
| Part | low | high |
|---|---|---|
| Motors: 6 x RobStride 04 (255), 4 x RobStride 03 (225) | 2,430 | 2,430 |
| Computer: Raspberry Pi 5 | 130 | 160 |
| IMU | 57 | 64 |
| CAN adapters | 42 | 83 |
| Safety controller board | 10 | 30 |
| Battery: 2 x 6S 8 Ah 100C LiPo in series / a 13S high-current pack | 180 | 650 |
| Charger | 60 | 90 |
| Emergency stop, contactor, breaker, 5 V supply | 76 | 120 |
| Cables and connectors | 124 | 150 |
| Machined frame, legs, feet | 450 | 900 |
| Bearings, screws, profiles | 254 | 300 |
| Camera, microphone | 40 | 80 |
| **Parts, before shipping and tax** | **3,853** | **5,057** |

With shipping, customs and VAT, taken as 25 to 65 % on top: **about $4,800 to $8,350**, at 51.4 TL per dollar
(2026-12-19) **about 250,000 to 430,000 TL**. The tax part is the weakest number: the duty depends on the customs code, and this
is above the 1,500 euro limit for personal parcels, so a customs broker would have to say. Tools, a second set of parts and a safety
frame are not included; two spare motors would add about $480 before tax.

Compare: fullyopenhml lists about $5,800 for 23 joints, mostly printed; thenar-jx1 about 712,000 Indian rupees landed.

**Arms:** six motors $870, and roughly $100 to 250 more for structure, cables and bearings (a guess, not quoted): $970 to 1,120 in
parts, **about $1,200 to 1,850 landed** with the same 25 to 65 % on top.

## Battery
The search below draws up to 5.1 kW of mechanical power at take-off, roughly 130 A at 48 V with 80 % efficiency. An ordinary e-bike pack
(20 to 60 A) cannot give that; two 6S 8 Ah high-current LiPo packs in series can, on paper.
