# SignLingo 

## Learn ASL, one sign at a time - Created for SheHacks10+

### The Problem: 
ASL classes aren't often accessible leading users to rely on online resources to learn ASL through Youtube videos and static images.

Users do not receive feedback on whether or not they are positioning their hands properly to replicate these visuals. Instead of creating another translator we wanted to create a to tool that addresses the root issue in bridging communication by educating.

### The Solution:
An application designed to show users how to correctly sign letters, numbers and words. It would be in an app like format including profile features, leaderboard rankings and exp. We focused on hand detection and testing the user's knowledge.   

### What We Used:
- Python
- MediaPipe
- OpenCV
- Gemini API - for specific feedback

### What Our Code Does:
Our code uses OpenCV for the camera, screen and UI while MediaPipe is used for hand understanding and landmark tracking. We started with creating our own ASL database to use the degrees and angles in the hand to associate them with letters. 

### Future Work 
- Creating backend features such as accounts to save user data and progress

- A learn mode incorporating visual aids before testing their knowledge

- We plan to use more specific coordinates to allow Google Gemini the ability to provide more accurate feedback to users, as they learn more complicated skills. 

- We also plan on expanding our database beyond ASL, we want to incorporate other sign language variants such as QSL, MSL etc. 



