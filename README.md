# Extracting Lithium Extraction
## Description
I am interested in better understanding deep learning as a way of seeing. Throughout this course, and in many of the math courses I have taken, the topics that have interested me the most have explored some type of data compression. In deep learning, embeddings, autoencoders, and applied analysis with PCA point to a question of what reduced assemblages of the dataset are most crucial for making sense of the data as a whole. With images, there is greater ability to see and better understand what data is kept and what is redundant.

Intermediate analysis (using feature activation maps, for example) in neural networks also makes some human meaning out of network architecture. To really understand deep learning as a model for human thinking, or understand where it diverges, it is important to understand what is occurring at different layers, even if this "thinking" and "attention" does not resonate with the categories and representations we as humans understand our brain processes to employ.

I am a math and anthropology double major. In anthropology, I am interested in affect, perceptibility, emergence, and nonrepresentation. This is attention to the lower-level thinking that composes our everyday, ordinary experiences. It is under-theorized and historically under-researched in favor of more structural and easily analyzed models of human thought and experience. This happens in part because of our limited understanding of what occurs beneath the level of perceptibility (pre-conciousness, "automatic" movements and reactions) and so I believe understanding analogous structures in artificial neural networks is fruitful, even if not entirely extrapolatable to the human mind. Working on this project has sparked an understanding of a more conceptual—perhaps anthropomorphic—side of deep learning, one that has helped me make sense of the mathematically-justified decisions we have studied, and inspired me with paths for other analytic and interpretive projects with AI. 

With these motivations in mind, in this project, I have looked at lithium extraction sites. I am drawn to extraction infrastructure for its criticality-invisibility paradox, whereas actual material sites are often occulted and delocalized as to be primarily understood as abstract nodes in global networks that make possible nearly all aspects of our everyday lives. I first became interested in lithium extraction specifically this spring, while studying abroad in South America, and visiting several salt-bed *salares* where this extraction occurs. They are striking landscapes with incredible geometric patterns, materials, colors, and the site of major issues around indigenous sovereignties and global superpower alignments. Their increased footprint on the Earth and in social-political discourse comes as lithium's demand increases as a key raw mineral in "green energy," which is where poesis emerges in this project. Focusing on what makes these sites perceptible, recognizable, and understandable in AI vision connects under one exploration their delocalization, occultation, striking colors, and a technology in part shaping their materialization. 

## Dataset
The primary dataset utilized in this project is an open, ML-ready collection of satellite imagery capturing mining areas (Jasansky et al. 2024). It organizes 2048x2048 pixel Sentinel-2 imagery with metadata classifying mine type (surface, placer, underground, brine & evaporation) and scale (artisanal, industrial). For this project, I extracted solely areas labeled "brine & evaporation," all of which are "industrial" scale. One observation in this dataset corresponds to a single image. 

In working with this dataset, I encountered some questions that motivated me to explore alternative routes. With the extraction of solely "brine & evaporation" sites, there were still several images that did not visually resemble in RGB the bright turquoise and yellow evaporation ponds I expected, although they were beautiful. This observation exposed the differences between a brine extraction site as a geographic/industrial classification and a visually identifiable brine evaporation pond as a particular physical feature. This begins poking at my questions motivating this project, but I wanted to seek alternative datasets as well. First, I utilized a dataset I was already familiar with of GIS polygons surrounding lithium extraction sites in Chile, Bolivia, and Argentina to extract masked Sentinel-2 imagery first (Mihalasky et al. 2020). This dataset was visually different than the first, but still not filled with exclusively the ponds I imagined, further complicating the idea of a lithium extraction site. Finally, I downloaded a single Sentinel-2 images of a typical evaporation pond and extracted masks of the pond using supervised classification (Gamma Earth 2026). These latter two datasets were interesting to work with, but I decided not to continue with them in this project due to minimal percieved methodological benefit. Since this data has been collected and worked with preliminarily, I would love to work with them on a later activity with less constraints after what I have learned working with the first dataset in this project. 

## Algorithms
### ResNet-50 & PCA
With the filtered Jasansky et al. dataset, I processed 52 satellite images of lithium brine-sites with the pre-trained ResNet-50 convolutional neural network to generate embeddings. First, the images were standardized to 224 x 224 pixels with black padding utilized to preserve aspect ratios. I was careful methodologically to preserve spatial resolution; all images were captured with the same sensor so began with identical resolutions. I selected ResNet-50 for its wide, general use and training on the large ImageNet-1k dataset, understanding this neural network as one of the most generalized and neutral accessible options. After passing these images through the 50-layer network, I obtained a 2,048-dimensional embedding for each image. 

I then reduced these embeddings to two dimensions using PCA to visualize similarities between them. The first two components explained 20.6% total variance in the data. I then extracted the mean and standard deviation of the red, green, and blue values from each image and reduced these six features to two dimensions using PCA, offering a simple baseline for comparison to ResNet-50. 

Within ResNet-50, I also compared three distinct "stages" of its neural network. While the entire model has 50 layers, I compared results at major stages in the convolutional network: one with 512 channels, one with 1,024, and one with 2,048. These represent different "level" thinking, confronting my motivating questions. The first stage represents intermediate visual patterns and textures, the second more complex combinations of visual features, and the third deeper more abstract representations. Comparing these layers allows an investigation of how visual information changes as it passes through the network. 

Within each intermediate stage, I compared feature activation maps. In each stage, I selected the five channels with the most variance across all 52 images. For these channels, the images with the highest and weakest activations were compared visually. I later honed in on the third stage as it represents the most abstract, higher-level representations and it immediately precedes the fully-connected layer that produces the embedding used in PCA.

### Autoencoder
To emerge pixel-level similarity and "important" visual features rather than analyze and compare pre-trained content activation, I trained an autoencoder on the same 52-image dataset. I first split the dataset into a 42-image training set and 10-image validation set. I chose a small, fully convolutional PyTorch autoencoder with a mirrored decoder for neutrality and to match the small size of the dataset. It was trained on MSE loss, Adam, and 60 passes/epochs. This autoencoder as a whole serves as a comparison to ResNet-50. 

I used a variable (LATENT_CH) in the latent space at three different values to compare reconstruction results. The latent dimension was calculated by 14 x 14 x LATENT_CH where LATENT_CH = 8, 4, 2. Input images and their corresponding reconstructions were then compared at each of these levels visually. I also reduced these spaces to two dimensions using PCA and compared their similarities and distributions. 

## Results 
All data instructions are in [`data/README.md`](data/README.md)

`python src/preprocess.py`

The pre-trained ResNet-50 embeddings and subsequent PCA show visible concentrations and groupings, suggesting the model captures visual similarities beyond basic color information. Compared to the PCA of the RGB statistics, the embeddings are much less dispersed, and grouped according to interesting common forms. 

![PCA projection of ResNet-50 embeddings showing similarities between lithium extraction sites](Figure%13.png)

PCA in the pre-trained ResNet model shows groupings along similar compositions. Notably, the images with nodal graph-like landscapes are grouped together. Especially complex landscapes are outliers. There are some groupings of different images with vastly different colors but similar shapes. It is clear that this model is able to find similar features beyond what words can sometimes express. That it is, it groups images together that are not easily similar in description. This suggests that the model can be used to find relationships beneath what human's can express or readily notice, even with purely visual information. 

Examining intermediate activation maps shows that different images produce substantially different responses across individual channels. Several images produced strong responses across multiple channels, which suggests common learned visual characteristics.  The strongest activations appear to be associated with combinations of surface texture, irregular patterns, and linear/nodal infrastructural arrangements. These are interesting visual observations of what makes these images particularly distinctive in this model's "thinking," not definitive descriptive identifications of what individual channels detect. 

![Original and reconstructed satellite imagery with LATENT_CH=8](output.png)
*Original (top) and reconstructed (bottom) images with LATENT_CH=8*

The autoencoder preserves large-scale spatial distributions and elements as particularly "visually constitutive," while finer details are lost. The loss of particularly striking vibrant colors in an otherwise dull landscape especially stuck out to me. This reveals that the autoencoder trains for reconstruction quite neutrally, while humans remember these striking yet small details as particularly distinctive and constitutive of the landscape. The training and validation images appeared interspersed throughout the PCA projections, suggesting that the model was not overfit. 

![PCA projection of the autoencoder latent space, with blue indicating training data and orange indicating validation data](Figure12.png)
*Latent space PCA with LATENT_CH=8, blue = training; orange = validation*

Together, these results suggest that visual similarity in extraction landscapes is not reducible to color alone, but is greatly determined by weighted emphasis on particular characteristics. Texture, spatial arrangements, surface patterns, and other combinations of visual characteristics also showed to contribute to how images are represented and grouped. A pre-trained model on a large, general dataset found similarities that were not "useful" to preserve for reconstruction due to size or similarity, but are particularly distinctive to a human eye. This, of course makes sense given the additional context of training, but reveals the uneven application of attention when visually understanding, remembering, and classifying an image in human brains, even when these specific characteristics are beneath conscious reasoning or classification. 

![Feature activation maps, with yellow indicating stronger activity and purple indicating weaker activity](Figure%11.png)
*Activation maps with yellow = stronger activity and purple = weaker activity*

## References
Gamma Earth. 2026. “Lithium Evaporation Ponds.” Demo Datasets, September 4. [https://www.gamma.earth/demo-datasets/](https://www.gamma.earth/demo-datasets/).

Jasansky, Simon, Victor Maus, Mirela Popa, and Anna Wilbik. 2024. “Global ML-Ready Dataset for Mining Areas in Satellite Images.” Version 1.0.0. Zenodo, November 21. [https://doi.org/10.5281/ZENODO.14195737](https://doi.org/10.5281/ZENODO.14195737).

Mihalasky, M. J., D. A. Briggs, M. S. Baker, B. W. Jaskula, K. Cheriyan, and S. W. DeLoach-Overton. “Lithium Occurrences and Processing Facilities of Argentina, and Salars of the Lithium Triangle, Central South America.” U.S. Geological Survey, 2020. https://doi.org/10.5066/P9RLUH4F.




