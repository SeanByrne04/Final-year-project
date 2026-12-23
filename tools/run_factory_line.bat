@echo off
title Factory Line Launcher
REM ============================================================
REM  One-click launcher for the factory line simulation (WSL2)
REM  Window 1: Gazebo + UR5e + MoveIt 2 + RViz + gripper bridge
REM  Window 2: waits for Gazebo, then runs the pick_place node
REM ============================================================

REM ---- Settings: change these if yours are different ----
REM  Check your distro name with:  wsl -l -v
set DISTRO=Ubuntu-24.04
REM  Your ROS 2 workspace inside WSL
set WS=~/ros2_ws

echo Checking WSL distro "%DISTRO%"...
wsl -d %DISTRO% -- true
if errorlevel 1 (
    echo.
    echo Could not start WSL distro "%DISTRO%".
    echo Run "wsl -l -v" and set DISTRO at the top of this file to the name shown.
    pause
    exit /b 1
)

echo Closing any simulation left over from an earlier run...
wsl -d %DISTRO% -- bash -c "pkill -f 'gz sim' ; pkill -f 'ros2 launch factory_line' ; pkill -f pick_place ; true"
timeout /t 2 /nobreak >nul

echo Starting Gazebo, MoveIt 2 and RViz...
start "Factory line - simulation" wsl -d %DISTRO% -- bash -c "source /opt/ros/jazzy/setup.bash && source %WS%/install/setup.bash && ros2 launch factory_line factory_line.launch.py; echo; echo Simulation stopped. Press Ctrl+D or close this window.; exec bash"

echo Starting the pick and place node (it waits for Gazebo first)...
start "Factory line - pick and place" wsl -d %DISTRO% -- bash -c "source /opt/ros/jazzy/setup.bash && source %WS%/install/setup.bash && echo Waiting for Gazebo to start... && until gz service -l 2>/dev/null | grep -q '/create$'; do sleep 2; done && echo Gazebo is up, giving the controllers and MoveIt 2 a few seconds... && sleep 10 && ros2 run factory_line pick_place; echo; echo pick_place finished. Run it again with: ros2 run factory_line pick_place; exec bash"

REM ---- Optional: also open the ML proof of concept (Windows). ----
REM  Remove "REM" from the next line and set your own paths:
REM start "ML proof of concept" cmd /k "C:\path\to\venv\Scripts\python.exe C:\path\to\main.py"

echo.
echo Both windows are starting. You can close this one.
timeout /t 5 >nul
