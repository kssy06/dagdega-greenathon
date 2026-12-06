# Dagdega pitch script (4 minutes)

Koussay: slides 1-4 and 10-11. Youssef: slides 5-9. Press N during the pitch to see these lines under each slide.

## 1. Title (Koussay)

Hi, we are team Dagdega. I'm Koussay, and this is Youssef. We built a small AI that finds trash on the sea floor, even in murky water, live on an iPhone, with no internet.

## 2. The problem (Koussay)

Under water, colours disappear. After 5 metres, only 6% of the red light is left, so every image turns green or blue. Add murky water and glare from the robot's lamp, and trash starts to look like rocks, sponges or urchins. Our goal: find 7 kinds of trash, not confuse them with 5 kinds of animals, in real time, on a cheap underwater robot.

## 3. Data (Koussay)

First, we checked the data before touching any model. 5,323 images, 12 classes. Some classes had 7.5 times more examples than others, so we repeated the rare images to bring that gap down to 4.7. You can see the small bars grow. And zero copies between training and test, so our test score is honest.

## 4. Our method (Koussay)

Our method has two ideas, both from underwater physics. One: during training, we make the water look worse on purpose, with the real physics of light and the real water colours of the dataset. This costs nothing on the phone. Two: a tiny layer at the start of the AI, only 12 numbers, that fixes the colour of each image, like an automatic white balance. Youssef will show the results.

## 5. Results (Youssef)

Thanks Koussay. On normal test images, the standard model is slightly better: 58.7 accuracy, averaged over 3 trainings. Then we made the same test images look worse with physics: simulated murky water and simulated deep, dark water. There, the standard model keeps only half of its accuracy. Ours keeps 91%. That's plus 16 points in simulated murky water and plus 23 in simulated deep, dark water. To be honest: we lose 1.3 points on clean images.

## 6. Live demo (Youssef)

Now the live demo. This is our iPhone 15 in airplane mode with Wi-Fi off, filmed today. These are test images the model never saw. The boxes appear live: the app shows about 30 images per second and about 11 milliseconds per image. You can try it yourself: click a picture, zoom in, and point our phone at it.

## 7. On the phone (Youssef)

On the phone it is fast and stable. The app shows 30 images per second, the top level of the scale. Displayed processing times were around 11 to 12 milliseconds; we did not measure the 95th percentile. The displayed FPS stayed at 30 after 20 minutes. Power is about 2 watts for the whole phone, a rough estimate from the battery. The model is only 5.4 megabytes. Half precision costs 0.2 points; 8-bit costs 14, so we use half precision.

## 8. Automation (Youssef)

We also built an AI agent that runs every experiment for us: it plans, trains, tests and compares each model. Model selection uses validation results; the test set is only evaluated for the final report. Everything is saved and can be repeated.

## 9. Robot mission (Youssef)

Bonus: we simulated a robot mission on the real test videos. The ROV simulation processed every frame under an assumed 30 milliseconds per image, and followed 226 pieces of trash. Koussay.

## 10. Scale (Koussay)

And it can scale. The same small model is also exported to ONNX, a format for Android, Raspberry Pi or Jetson; so far we measured it only on the iPhone. For a new place, the agent can retrain it with the same pipeline. It works offline, so a fleet of cheap robots could map the trash and tell divers where to clean.

## 11. Conclusion (Koussay)

To sum up: accurate, much more robust in simulated murky water, and it fits in a phone, ready to ride on a cheap underwater robot. Next: real dives, a real power meter, and bigger models. Thank you.
