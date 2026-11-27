#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Запуск всей обработки лабораторной работы 3.7.3. Рисунки -> ../figures."""
import os
import runpy

HERE = os.path.dirname(os.path.abspath(__file__))
os.chdir(HERE)
for name in ["analyze_velocity", "analyze_cable_afc", "analyze_open_line", "analyze_model"]:
    print("\n" + "=" * 70 + f"\n{name}.py\n" + "=" * 70)
    runpy.run_path(os.path.join(HERE, name + ".py"), run_name="__main__")
