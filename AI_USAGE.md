

## Tool: Claude Opus 5.5

## Pre-processing

**Instructions:**

- Use the Zenodo mining-area GeoPackage to find the sites labeled `Brine & Evaporation Pond`.
- Download Sentinel-2 Level-2A red, green, and blue bands (10 m) for them from Microsoft Planetary Computer.
- Crop each image to its mine polygon plus 500 m, using the other polygon layers as fallbacks, and stretch the contrast.
- Resize to 224 x 224, keeping the aspect ratio and padding with black.

**Checks:** I compared polygon boundaries with the satellite imagery. Some sites labeled as brine or evaporation ponds looked more like oil and gas landscapes.

**Decisions:** I cropped to the mine polygons instead of the satellite tile footprints. I kept all 52 sites with usable polygons without screening them by eye, so a dataset label does not guarantee a visible evaporation pond.

## ResNet50 analysis

**Instructions:**

- Extract a 2,048-value embedding for each image with pretrained ResNet50, plot the images with PCA, and let me click a point to see its image.
- Compare layer2, layer3, and layer4 by finding the channels whose average activation varies most across images, excluding the black padding.
- Show the strongest and weakest images for the most variable channels, including five layer4 channels.

**Checks:** I compared activation heatmaps with the original images to see where each channel responded.

**Decisions:** I used the padding-masked averages to choose channels. I treat the results as exploratory: ResNet50 was trained on ImageNet, single channels have no assigned meaning, and masking does not remove the padding's effect inside the network.

I also prompted Claude to summarize my prompts and filtered for the relevant ones for this file.
