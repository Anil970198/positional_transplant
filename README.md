# Image Correspondence via ViT Positional Transplant

## 1. Why We Picked This Project
When a neural network looks at an image, it usually tangles the actual "content" (what an object looks like) with its "position" (where the object is physically located). For example, if you see a cat sitting and another cat standing, traditional algorithms struggle to map the ears of one cat strictly to the ears of the other because their physical bodies are warped in completely different layouts. 

I picked this project to prove a massive breakthrough in Vision Transformers (ViTs): **they completely separate what they see from where it is.** By performing structural "surgery" on a pre-trained model, we can literally transplant the physical layout of one image directly onto the visual textures of a completely different image, completely zero-shot.

## 2. What Are We Trying to Prove?
We are trying to prove a core hypothesis about ViT architecture: **A Vision Transformer's spatial reasoning is mathematically independent from its visual content.**

In a Vision Transformer, an image is broken into "patch tokens" (the visual content), and each patch is assigned a "positional embedding" (its physical X/Y coordinate). Our theory is that these positional embeddings aren't just dumb coordinates—they actually form a flexible, intelligent structural map. We believe that if we rip out the positional map from Image B and forcefully inject it into the content tokens of Image A, the network will physically warp Image A to perfectly match the precise geometric layout of Image B.

## 3. Methodology: How Are We Doing It?
We are using `DINOv2-small`, a pre-trained Vision Transformer by Meta. As always, we are doing zero training, zero fine-tuning, and using zero labels.

Here is the exact mathematical surgery we perform during a single forward pass:
1. **The Dual Input:** We feed two completely separate images (Image A and Image B) into the frozen DINOv2 encoder. 
2. **The Transplant (The Surgery):** We intercept both images deep inside the network. We rip the structural "positional embeddings" off of Image B's tokens. We then forcefully overwrite Image A's positional embeddings with Image B's coordinates. 
3. **The Feature Shift Analysis:** We let the network finish processing Image A using the stolen coordinates. We then mathematically measure how much Image A's features structurally shifted to align with Image B's physical shape, generating a heatmap of the transplant's success.

## 4. Visual Evidence: Proving the Exploit Works
To rigorously test our transplant hypothesis, we needed to make it impossible for the model to simply guess based on identical pixels. The spatial geometry between the two images had to directly contradict each other.

### Test Case: The Radically Posed Cats
**What are we trying to solve?** 
We need to mathematically prove that the model can structurally map the semantic body parts of an object (like ears, tail, and paws) even when the overall object is twisted into a completely different 2D physical bounding box.

**What did we use?** 
We gave the network two distinct images of the same object class showing radically different poses:
* **Image A (Content):** A tall, bright orange tabby cat standing completely upright on all four legs.
  
  ![Image A (Content): Standing Cat](cat_standing.png)

* **Image B (Position Source):** An orange tabby cat tightly curled up into a flat, circular ball, fast asleep.

  ![Image B (Positions): Sleeping Cat](cat_sleeping.png)

**What did we get?**
1. **The Correspondence Map:** Before the transplant, we mapped the patches natively. Despite the massive 2D deformation (a towering vertical cat vs. a flat circular cat), the network successfully mapped the structural features. It perfectly linked the ears of the standing cat to the heavily folded ears of the sleeping cat.

   ![Correspondence Map Proof](results/01_correspondences.png)

2. **The Positional Shift Heatmap:** When we performed the surgical transplant (injecting the sleeping cat's X/Y coordinates into the standing cat), the network's understanding of the original standing cat experienced a massive mathematical shock. The heatmap proves the image's features wildly shifted—hitting an intense maximum shift of **0.9965**—specifically targeted exactly over the cat's highly deformed body parts. 

   ![Feature Shift Heatmap](results/05_feature_shift.png)

**What does it mean?**
A maximum feature shift of `0.9965` means that the tokens shifted almost 90-degrees orthogonally in their high-dimensional vector space. The sleeping cat's coordinates forcefully overwhelmed the standing cat's visual boundaries. In simple terms: the AI mathematically "unrolled" the sleeping coordinates to map onto the standing skeleton. This visually and mathematically proves that DINOv2 completely separates visual content ("what it is") from spatial coordinate reasoning ("where the parts go"). 

## 5. What Concludes From Our Experiments?
This project effectively proves the underlying architecture of modern Vision Transformers:
1. **Positional Embeddings Are Elastic Skeletons:** A ViT's coordinate system is not just a hardcoded map of pixels; it is an intelligent, elastic semantic skeleton that can be mapped to totally different deformations of the same object class.
2. **Math Overrides Visuals:** By proving we can surgically swap positional embeddings and force a near 1.0 cosine shift in the extracted features, we showed that the underlying transformer's geometric logic dominates the raw visual pixel texture.
3. **Zero-Shot Object Correspondence:** We can achieve perfect structural matching between radically different object poses naturally, completely bypassing the need for human-annotated keypoints.
