# Video script — about 9 minutes

Gradescope wants a **file**, not a link. Max **10 minutes**. **Nathan, Edwin, and Christopher each speak.** No PowerPoint is required. This deck is only so the camera has something to look at. Leave the last two minutes for the live predictions.

Record a screen share plus your face. One person advances slides. Read the lines if you want; they are written to be said out loud.

Before you start, from the repo root:

```bash
.venv311/bin/python report/demo_predict.py
```

That loads the model we actually submitted (1,792 photos) and predicts three Dec 6 photos that are **not** in that gallery. Expected errors: **13.9 m, 2.5 m, 5.5 m**. Run it once before recording so the weights are warm.

---

## 0:00 — Title (Nathan) · slide 1

"We're group 142928. I'm Nathan. This is Edwin and Christopher. The project is Image2GPS: given a phone photo, say where on Penn's campus it was taken. Our entry on the leaderboard is Ben Franklin's Compass."

## 0:25 — The problem (Nathan) · slide 2

"The test region is the block from 33rd to 34th, Walnut to Spruce. The score is the average distance, in meters, between our guess and the true GPS. Lower is better. The hidden test has 120 photos.

The course baseline, a ResNet that regresses latitude and longitude, scores 63 meters. Our model scores 8.72 meters, sixth of 29 teams. That's about seven times closer."

## 1:15 — How we took the photos (Christopher) · slide 3

"Edwin and I collected the photos. iPhone, location turned on for the camera. At each spot we stood on a walkway, held the phone upright, no zoom, and took about eight photos while turning. Then we walked 8 to 15 meters and did it again.

We checked that the first photo of each session actually had GPS in it. We copied the original files. If you send them through a messaging app, the GPS gets stripped.

That was 1,782 photos on December 4, then 396 more on December 6 to fill gaps. 2,178 photos at 110 places."

## 2:35 — Cleaning and the split (Edwin) · slide 4

"I built the pipeline that turns those files into a dataset. It reads the GPS out of each photo, converts it to decimal degrees, and records a hash of the file.

A photo is dropped if it can't be opened, has no GPS, is outside the campus box, or is an exact duplicate. We logged every drop. Nothing was dropped.

We split by place, not by photo. All eight views of one spot stay in the same split, so the test set isn't just a copy of a training photo from another angle. That's 1,616 train, 234 validation, 338 test. The dataset is on Hugging Face; the link is on the slide."

## 3:55 — What we tried first (Christopher) · slide 5

"I also trained GeoNet, a ConvNeXt that predicts a location directly and mixes that with its own nearest photos. We did not submit it. The comparison on the next slide is what picked the final model, and Nathan built that."

## 4:20 — The model (Nathan) · slide 5, then 6

"We stopped trying to regress the coordinates. We look the photo up.

MegaLoc is a network already trained to recognize places. It turns the photo into a descriptor. We compare that to descriptors of our 1,792 labeled photos, take the five most similar, and average their GPS, weighted toward the closer matches.

On our own tests, an ImageNet CNN used the same way was about 40 to 60 meters off. Generic DINOv2 was about 27 to 40. MegaLoc was about 13 to 17, with no training on our photos. Flips, larger inputs, and re-ranking the matches didn't help. We kept the simple version.

It runs in about a fifth of a second per photo on CPU, which is what the grader uses."

## 6:05 — Leaderboard (Nathan) · slide 7

"We submitted three times. October 28 was the baseline, 63 meters. December 6 is the model we kept: 8.72 meters, sixth.

On December 7 we tried a bigger gallery, all 2,188 photos. It looked better on our own test, 17 meters down to 15. On the hidden set it scored 9.84, worse. With only 120 hidden photos, a one-meter swing is noise, so we kept 8.72."

## 6:50 — What else we checked (Nathan) · slide 8

"Two things for the exploratory part.

The grader can't download MegaLoc, so the network is reimplemented in plain PyTorch and the whole photo gallery sits inside the one weights file.

And we distorted our test photos. Making them darker or brighter barely matters. Shrinking them, compressing them, cropping them, or blocking part of the frame does. That's the failure mode: losing the scene, not a change in lighting."

## 7:40 — Live predictions (Nathan, others watch the screen) · slide 9, then the terminal

"These three photos were taken December 6. They are not in the gallery the submitted model searches, so it cannot just find the same file.

I'll run it."

Switch to the terminal. Run:

```bash
.venv311/bin/python report/demo_predict.py
```

When the table prints, read it:

"13.9 meters, 2.5 meters, and 5.5 meters. Same ballpark as the 8.72 meter hidden-set average. The second one is almost on the spot. The first one is a bit farther, which is what happens when the nearest labeled photo is around the corner rather than at the same place."

If you have time, open one of the three JPEGs on screen next to the table so they see the photo, not just the numbers.

## 8:40 — Close (Edwin) · slide 10

"That's the project. Dataset and code are linked on the slide. The submitted model is Ben Franklin's Compass, 8.72 meters. Thanks."

Stop the recording. Don't add a second take onto the end; trim in the editor instead.
