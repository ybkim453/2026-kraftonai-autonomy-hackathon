# stats: 171 episodes, 17970 records, 189 s

- by_block: A 40, B 42, C 76, D 13
- records_by_block: A 7200, B 5040, C 4560, D 1170
- by_family: accel 14, brake 16, curve 15, lowspeed 12, mixed 61, scurve 19, sharp 21, straight 13
- by_start: lag 14, nominal 67, offset 38, rest 14, warmup 38
- by_scene: bay 53, channel 85, open 33
- by_day: clean 28, fog 29, overcast 32, rain 39, sunny 43
- done: horizon 171
- severity hist [0, (0,0.6), (0.6,0.9), (0.9,1.2), (1.2,1.5]]: [28, 21, 37, 41, 44]
- d_target hist 8..18: [2439, 1950, 1728, 1210, 1819, 1769, 1502, 2023, 1113, 2417]
- action mean [0.344, 0.001, -0.002] std [0.3, 0.16, 0.182] saturation [0.03, 0.0, 0.017]
- mean |d delta| per decision 0.034 rad; visible fraction 1.000
- expert score (recorded part): mean 92.9 min 57.6 p10 83.7 p50 95.2
- expert by family: accel 94.4, brake 94.9, curve 92.4, lowspeed 94.4, mixed 90.6, scurve 95.0, sharp 94.5, straight 93.2
- es_rms 0.84 en_rms 0.87; cut front 297 back 0; discarded 0
- validate: PASS warnings [] stats {'n_episodes': 171, 'n_records': 17970, 'exact_duplicate_frames': 19, 'near_duplicate_frames': 124, 'turning_fraction': 0.19, 'd_target_range': [8.01, 17.99]}
