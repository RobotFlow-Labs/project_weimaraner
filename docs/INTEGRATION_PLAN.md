# Integration Plan (ANIMA Stack)

## Targets
1. `anima-ros2-bridge`
2. `anima-Ros2-Gazebo`
3. Wave-10 container runtime

## ROS2 Interface Draft
### Inputs
- `/camera/visible/image_raw`
- `/camera/ir/image_raw`

### Outputs
- `/weimaraner/fused/image`
- `/weimaraner/detections/yolo26`
- `/weimaraner/weather_embedding`

## Runtime Modes
1. Fusion only
2. Fusion + YOLO26
3. Fallback visible-only YOLO26

## Deployment Profiles
1. Dev (Mac Studio): backend auto -> mlx/cpu path.
2. Train (Vast.ai): backend cuda.
3. Demo (edge): profiled minimal block count + tuned YOLO26 variant.

## Integration Steps
1. Wrap pipeline as ROS2 node with configurable backend/model path.
2. Add compose profile for simulator loop.
3. Add health endpoints and watchdog restart policy.
4. Add recorded bag replay tests for regression.
