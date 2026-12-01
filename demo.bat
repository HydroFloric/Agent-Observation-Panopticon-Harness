@echo off
REM Panopticon Quick Demo Launcher (3 nodes, 5 cycles, Condition C_50)
py -m orchestrator.run --demo --mock --condition C_50 %*
