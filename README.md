# Robot_vision_final_project
Final project of Robot Vision class

## Goal
The goal of this project is to build a real-time digital twin that tracks the 6-DoF pose of an object with a single webcam and AprilTags, and to mirror its motion in ROS (RViz/Gazebo) in real time. We will also measure the accuracy of the estimated pose.

## Approach
We will calibrate the webcam and estimate tag's pose from its four detected corners. A fixed reference tag defines the world frame, and the object pose relative to it is published to update the model in RViz/Gazebo. For evaluation, we will measure the position error.

## Roles
* Maryam : Building the digital twin in Gazebo/RViz.
* Junbeom : Camera calibration and pose estimation.
* Aryan : Design and run the experiments.

## Demo
The demo will show the webcam and RViz/Gazebo side by side, with the virtual model following the real object as we move it by hand. We will also present the accuracy results.
