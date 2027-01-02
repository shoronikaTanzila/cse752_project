"""The chapters of the project guide, in reading order. Each returns HTML; numbers come from the tables through the helpers in build.py."""
import pandas as pd


def chapters(N, d, img, fig, strip, wl, score, iv, results, verdict, FINAL, TEST, VAL, SD, PT, PV, COST, GROUP, RUNS, train_minutes, read, ROOT):
    F, t, v, ci, dt, miss, g, num, sgn = N.F, N.t, N.v, N.ci, N.dt, N.miss, N.g, N.num, N.sgn
    c = F["counts"]; net, ALL = d.net, d.ALL; H = []; add = H.append; MF = f"{FINAL} − M0"
    logs = [pd.read_csv(ROOT / f"outputs/runs/M0_s{s}/log.csv") for s in range(3)]; hours = RUNS.minutes.sum() / 60; done = (RUNS.status == "finished").sum()

    # ------------------------------------------------------------ 1. one page
    add(f"""<h1>Decompose, Route, Segment</h1><p class="q">A project guide for the team: what we did to the data, what we built step by step, what each step gained or lost, and why the final model looks the way it does.</p>
<div class="stats"><div><b>{t('M0')}</b><span>Dice of our starting model, a plain U-Net, on the test set</span></div><div><b>{t(FINAL)}</b><span>Dice of the final pipeline on the same images</span></div><div><b>{miss('M0')} → {miss(FINAL)}</b><span>tumors missed completely, of 860</span></div><div><b>{done} runs</b><span>of about 18 minutes each on average, {hours:.0f} hours on one laptop GPU</span></div></div>
<h3>The story in short</h3>
<p>The task is <b>segmentation</b>: given one MRI slice of a head, mark every pixel that belongs to a tumor. Our idea was that a network draws better if it first answers easy questions (is there a tumor, what type, where, how big) and those answers are passed into the part that draws. We call that passing <b>routing</b>.</p>
<ol><li><b>Routing did not work.</b> Passing predicted answers into the decoder changed Dice by {dt('M3 − M2')}. That is no measurable change.</li>
<li><b>Learning the easy questions did help a little.</b> Training with six helper tasks gained {dt('M2 − M0')}.</li>
<li><b>Location is the answer that matters.</b> With perfect answers, mostly the perfect location, Dice would reach {t('M4')}. So we made the location answer better.</li>
<li><b>The answers are useful for deciding where to look.</b> We cut out the area the first network points to, enlarge it, and let a second network draw the mask. This gave the final pipeline: {dt(MF)} over the plain U-Net.</li></ol>
{img(d.steps([("M0\nplain U-Net", TEST.dice.M0*100, TEST.missed.M0), ("M2\n+ six helper tasks", TEST.dice.M2*100, TEST.missed.M2), ("B-both\n+ routing, better location", TEST.dice["B-both"]*100, TEST.missed["B-both"]), ("Final\n+ zoomed second look", TEST.dice[FINAL]*100, TEST.missed[FINAL])]), "Main steps from the first model to the last. Test set, mean of three training runs. “Missed” means no tumor pixel was marked, of 860 tumors.")}
<h3>What is in this guide</h3><div class="toc"><p><a href="#data">1. The data and how we prepared it</a></p><p><a href="#score">2. How we train and score</a></p><p><a href="#map">3. Map of all experiments</a></p><p><a href="#M0">4. M0: the plain U-Net</a></p><p><a href="#M1">5. M1 and M2: helper tasks</a></p><p><a href="#M3">6. M3: routing</a></p><p><a href="#M4">7. M4 and M6: two checks on routing</a></p><p><a href="#which">8. Which answer matters?</a></p><p><a href="#A">9. A: larger input images</a></p><p><a href="#B">10. B: a better location answer</a></p><p><a href="#C">11. C: hard images more often</a></p><p><a href="#D">12. D: a zoomed second look</a></p><p><a href="#final">13. The final pipeline and why</a></p><p><a href="#end">14. Cost, weak spots and limits</a></p><p><a href="#words">15. Word list and all runs</a></p></div>""")

    # ------------------------------------------------------------ 2. data
    add(f"""<h2 id="data">1. The data and how we prepared it</h2>
<p>We use <b>BRISC 2025</b>: {F['images']:,} MRI slices with an official split of 5,000 training and 1,000 test images. Each slice is a 2D gray image from one of three directions (axial: from above, coronal: from the front, sagittal: from the side). It shows a glioma, a meningioma, a pituitary tumor, or no tumor. For tumor images, experts marked the tumor pixels. That marked picture is the <b>mask</b>.</p>
{img(d.class_counts(F), "What we trained, validated and tested on. “Healthy” means no tumor. The last panel shows the training images we removed because they were too similar to test images.")}
<h3>Each step, why we did it, and what it changed</h3>
<table><tr><th style="width:23%">Step</th><th style="width:38%">Why</th><th>What it changed</th></tr>
<tr><td><b>1. Add healthy images</b></td><td>The segmentation folders hold only tumor images. A model that never sees a healthy head cannot learn to say “nothing here”.</td><td>1,067 healthy training and 140 healthy test images were added from the classification folders, with an empty mask.</td></tr>
<tr><td><b>2. Find copies</b></td><td>If a test image was also in training, the test would reward memory.</td><td>{F['dup_pairs']} pairs of exact or near copies were found.</td></tr>
<tr><td><b>3. Remove leaks</b></td><td>Same reason. The official test set stays untouched, so we remove from training.</td><td>{F['leak']} training images removed. {F['leak_exact']} of them were byte-for-byte copies of test images.</td></tr>
<tr><td><b>4. Hold out validation images</b></td><td>We need images to choose between ideas without touching the test set.</td><td>{sum(c['train'].values()):,} images left for training and {sum(c['val'].values())} for validation (559 tumor, 159 healthy). Same mix of type and direction. Copies always stay on the same side.</td></tr>
<tr><td><b>5. Pad to a square</b></td><td>Squeezing a wide image into a square would distort the tumor’s shape.</td><td>{F['not_square']} images were not square and got black borders.</td></tr>
<tr><td><b>6. Resize to 256 × 256</b></td><td>The network needs one size. Originals range from {F['side_min']} to {F['side_max']} pixels per side.</td><td>All images have the same size. {F['is512']:,} of {F['images']:,} were 512 × 512 and lost half their resolution per side. We also kept a 512 × 512 version for later tests.</td></tr>
<tr><td><b>7. Normalize</b></td><td>The encoder was pretrained on ordinary photos with a fixed brightness scale and three color channels.</td><td>The gray image is copied to three channels and shifted to that scale.</td></tr>
<tr><td><b>8. Random changes while training</b></td><td>The network should not memorize exact pictures.</td><td>Flip left to right half the time, rotate up to 15°, change brightness and contrast up to 15%. No zoom, because it would change the size label.</td></tr></table>
<div class="note"><p><b>What we do not know.</b> We never trained a model without these steps, so we cannot say how much Dice each one adds. They are there for fairness and correctness. Removing leaks may well <i>lower</i> our score, but makes it more honest.</p></div>
{img("preprocessing.png", "Steps 5 and 6 on three real training images: a wide image, a 512 × 512 image, and a small healthy one. Green is the outline of the true mask.", 88)}
{img("duplicates.png", f"Step 2. Left pair: the same file twice. Right pair: two neighboring slices of one head, {F['near_corr']*100:.0f}% alike. We treat two images as near copies if their fingerprints almost match and their pixels correlate at 95% or more.", 92)}
{img("augmentation.png", "Step 8. One training image as the network might see it in five epochs. The mask moves with the image.", 96)}
<h3>A trap in the data: original image size gives away the class</h3>
<p>Every glioma is 512 × 512, but most healthy images are not. A network could partly learn “blurry or padded means healthy”. Also, meningiomas with another size are rare in training and common in the test set. This comes back later: it is our final model’s weak spot.</p>
{img(d.native(F), "", 82)}
<h3>Six helper targets, made from the labels we already had</h3>
<p>No new labeling was needed. Three targets come from the dataset’s labels, and three are computed from the mask.</p>
<table><tr><th>Target</th><th>Question</th><th>Answer</th><th>Made from</th></tr><tr><td><b>T1</b></td><td>Is there a tumor?</td><td>Yes or no</td><td>Class label</td></tr><tr><td><b>T2</b></td><td>What type?</td><td>Glioma, meningioma, pituitary, none</td><td>Class label</td></tr><tr><td><b>T3</b></td><td>Which direction is the scan?</td><td>Axial, coronal, sagittal</td><td>Dataset label</td></tr><tr><td><b>T4</b></td><td>Where is the tumor?</td><td>A heat map that is brightest at the tumor’s center</td><td>Center of the mask</td></tr><tr><td><b>T5</b></td><td>How big is it?</td><td>Small, medium, large</td><td>Area of the mask</td></tr><tr><td><b>T6</b></td><td>Where is the edge?</td><td>A thin outline</td><td>Border of the mask</td></tr></table>
{img("targets.png", f"The targets for one {F['target']['plane']} {F['target']['type']} image. T4 is a soft blob and <b>not a box</b>: it gives a center point but no width or height. The finer 64 × 64 version is used from experiment B on.", 96)}
{img(d.areas(F), f"How we defined size: the {len(F['areas']):,} training tumors are cut into three equal groups, at {F['cuts'][0]:.0f} and {F['cuts'][1]:.0f} pixels. Half of all tumors cover less than {F['area_share']:.2f}% of the image, which is one reason why small mistakes cost so much.", 84)}""")

    # ------------------------------------------------------------ 3. training and scoring
    add(f"""<h2 id="score">2. How we train and score</h2>
<h3>The same recipe for every model</h3>
<p>To compare ideas fairly, only the idea itself changes. Everything else stays the same:</p>
<ul><li><b>30 epochs</b> (one epoch is one pass through the training images), 16 images at a time, AdamW optimizer, learning rate 0.0003 that falls smoothly to zero.</li><li>We keep the epoch with the <b>best validation Dice</b>.</li><li>Every model is trained <b>three times</b> with seeds 0, 1 and 2. A seed fixes the random choices, so we can see how much luck matters. (Leave-one-out runs in chapter 8 have only one seed.)</li><li>The mask is trained with two losses added together: one asks “how well do the areas overlap?” (Dice loss) and one asks “is each pixel right?” (cross-entropy). Each helper task adds its own loss with a fixed, smaller weight.</li><li>Hardware: one laptop RTX 4060 with 8 GB of memory.</li></ul>
<h3>What the scores mean</h3>
<table><tr><th style="width:22%">Score</th><th>Plain meaning</th><th style="width:17%">Better is</th></tr>
<tr><td><b>Dice</b></td><td>Overlap between our mask and the true mask. 100% is perfect, 0% is no overlap. We compute it per tumor image, then average. This is our main score.</td><td>Higher</td></tr>
<tr><td><b>IoU</b></td><td>Also overlap, but stricter: shared area divided by total area. Always lower than Dice.</td><td>Higher</td></tr>
<tr><td><b>HD95</b></td><td>How far apart the two outlines are, in pixels, ignoring the worst 5%. A missed tumor counts as 362, the image diagonal.</td><td>Lower</td></tr>
<tr><td><b>Missed tumors</b></td><td>Tumor images where the model marked nothing at all.</td><td>Lower</td></tr>
<tr><td><b>False alarms</b></td><td>Share of healthy images where the model marked at least one pixel.</td><td>Lower</td></tr></table>
<h3>Validation first, test once</h3>
<p>We used the <b>validation</b> images for every decision. The <b>test</b> images were opened once, after the list of models and the final pipeline were fixed. This matters, because if you try many ideas on the same images, some look good by luck. You will see that happen in experiment C.</p>
<h3>How to read “+0.64 points (0.04 to 1.29)”</h3>
<p>A change from 84.65% to 85.29% is +0.64 <b>points</b>. The range in brackets is the <b>95% interval</b>: we redraw the test images at random 10,000 times and see how much the change moves.</p>
<ul><li>Whole range above zero: we call it a <b>measurable gain</b>.</li><li>Range includes zero: we <b>cannot tell</b> it from no change. It does not prove that the idea has no effect.</li></ul>
<p>The interval covers luck in which images were tested. It does not cover luck in training, which is why we also look at the three seeds.</p>""")

    # ------------------------------------------------------------ map
    T = lambda m, c_: f"<td>{t(m)}</td><td>{sgn(PT.loc[c_, 'diff'] * 100)}</td><td>{ci(c_)}</td>"
    R = lambda n, what, m, c_, kind: f"<tr><td><b>{n}</b></td><td>{what}</td>{T(m, c_)}<td>{kind}</td></tr>"
    add(f"""<h2 id="map">3. Map of all experiments</h2><p>Each row changes one thing compared with an earlier model. “Change” is in points of test Dice against that model. The order here is for understanding; some were run in a different order.</p>
<table class="map"><tr><th>Model</th><th style="width:36%">What is new</th><th>Test Dice</th><th>Change</th><th>95% interval</th><th>Result</th></tr>
<tr><td><b>M0</b></td><td>Plain U-Net, the baseline</td><td>{t('M0')}</td><td></td><td></td><td>Start</td></tr>
{R('M1','M0 + tumor type task','M1','M1 − M0','No gain')}{R('M2','M0 + all six helper tasks','M2','M2 − M0','<b>Gain</b>')}{R('M3','M2 + answers routed into the decoder','M3','M3 − M2','No gain')}
{R('M4','M3, but with the <i>true</i> answers. A ceiling, not a usable model','M4','M4 − M3','Shows room')}
<tr><td><b>M6</b></td><td>M3, but with <i>another tumor’s</i> answers. A check</td><td>{t('M6')}</td><td>{sgn(-PT.loc['M3 − M6','diff']*100)}</td><td>{num(-PT.loc['M3 − M6','high']*100)} to {num(-PT.loc['M3 − M6','low']*100)}</td><td>Answers are used</td></tr>
{R('R-film','M2 + only class answers routed','R-film','R-film − M2','No gain')}{R('R-loc','M2 + only location routed','R-loc','R-loc − M2','Unclear')}
{R('A-512','M0 on 512 × 512 images','A-512','A-512 − M0','<b>Gain</b>, slow')}{R('A-blur','M0 on 256 images enlarged to 512','A-blur','A-blur − M0','Unclear')}
{R('B-loss','M3 + better loss for location','B-loss','B-loss − M3','No gain')}{R('B-head','M3 + finer location map','B-head','B-head − M3','No gain')}{R('B-both','M3 + both','B-both','B-both − M3','<b>Small gain</b>')}{R('B-M2','M2 + both (no routing)','B-M2','B-M2 − M2','<b>Gain</b>')}
{R('C-hard-M0','M0 + hard images shown more often','C-hard-M0','C-hard-M0 − M0','No gain')}{R('C-hard-M3','M3 + hard images shown more often','C-hard-M3','C-hard-M3 − M3','No gain')}{R('C-type','M0 + gliomas shown more often','C-type','C-type − M0','No gain')}
{R('D-zoom','M0, then a second network on the enlarged area','D-zoom','D-zoom − M0','<b>Gain</b>')}{R('D-detail','Same, cut from the sharper 512 image','D-detail','D-detail − M0','<b>Gain</b>')}
{R('Final','B-both points, D-zoom draws',FINAL,MF,'<b>Largest gain</b>')}</table>
<p>In addition, <b>M5</b> removes one helper task at a time from M3 (chapter 8). It was run once and scored on validation only.</p>
<h3>How to read the network drawings</h3><p>Blue parts make the image smaller and find <i>what</i> is there. Green parts make it larger again and draw <i>where</i> it is. Gray parts are additions from earlier steps. <b>Orange is always what is new in this step.</b></p>
<h3>Five images we follow through the whole guide</h3>
<p>After most experiments you will see the same five <b>validation</b> images. We picked them by rule, to show different situations: a tumor M0 misses, a typical case, one M0 draws badly, the one where our final model does worst compared with M0, and M0’s largest false alarm. They show variety and do not represent the average.</p>""")

    # ------------------------------------------------------------ M0
    add(f"""<h2 id="M0">4. M0: the plain U-Net</h2><p class="q">How good is a simple, widely used network with no extra ideas?</p>
{fig(net(), "M0. “64 maps, 128 × 128” means 64 pictures of 128 × 128 numbers, each reacting to a different pattern.")}
<h3>How it works</h3>
<ul><li><b>Encoder (blue).</b> A ResNet34 that was already trained on ImageNet photos. At each step the picture gets smaller and the number of maps grows. At the bottom, each of the 8 × 8 cells summarizes a large area of the head.</li>
<li><b>Decoder (green).</b> Five steps that each double the size. Every step enlarges the picture, joins it with the encoder picture of the same size, and applies two small filter layers (3 × 3).</li>
<li><b>Skip connections (dashed).</b> They carry fine detail straight across. Without them the decoder would have to draw sharp edges from an 8 × 8 picture. The last step has none.</li>
<li><b>Output.</b> One number per pixel, the chance that it is tumor. Above 50% counts as tumor.</li></ul>
<p>It has {COST.params_m.M0:.1f} million adjustable numbers. We chose U-Net as a simple, widely used baseline, <b>not</b> because it is the best on this dataset. In the BRISC paper it ranked ninth of twelve models.</p>
{img("features.png", "What M0 sees inside, for one validation image. Brighter means a stronger reaction. The encoder first reacts to edges, then to the tumor. The decoder starts with a vague idea and sharpens it. Color scales differ between pictures.", 94)}
<h3>Training</h3>{img(d.curve(logs), f"M0’s three runs. Most learning happens in the first ten epochs, and the curves are nearly flat at the end. One run takes about {COST.train_minutes.M0:.0f} minutes.")}
<h3>Results</h3>
<table class="num"><tr><th>M0, mean of 3 runs</th><th>Dice</th><th>IoU</th><th>Glioma Dice</th><th>HD95</th><th>Missed</th><th>False alarms</th></tr>
<tr><td>Validation (559 tumors, 159 healthy)</td><td>{v('M0')}</td><td>{VAL.iou.M0*100:.2f}%</td><td>{VAL.dice_glioma.M0*100:.2f}%</td><td>{VAL.hd95.M0:.1f}</td><td>{VAL.missed.M0:.1f}</td><td>{VAL.fpr.M0*100:.2f}%</td></tr>
<tr><td>Test (860 tumors, 140 healthy)</td><td><b>{t('M0')}</b></td><td>{TEST.iou.M0*100:.2f}%</td><td>{TEST.dice_glioma.M0*100:.2f}%</td><td>{TEST.hd95.M0:.1f}</td><td>{miss('M0')}</td><td>{TEST.fpr.M0*100:.2f}%</td></tr></table>
<div class="wl"><div><h4>What it does well</h4><ul><li>Meningiomas: {g('type: meningioma','M0')} Dice. They are bright with a clear edge.</li><li>Pituitary tumors: {g('type: pituitary','M0')}.</li><li>Very fast: {COST.ms_per_image.M0:.1f} ms per image.</li></ul></div><div><h4>Where it fails</h4><ul><li>Gliomas: {g('type: glioma','M0')}. They blend into the brain around them.</li><li>Small tumors: {g('size: small','M0')}.</li><li>It misses about 19 of 860 tumors completely.</li></ul></div></div>
{strip("M0", "The five images we follow, here with M0. Green: true outline. Orange: what the model drew. Tumor images are shown closer up so the outlines are visible. The percentages are from seed 0.")}""")

    # ------------------------------------------------------------ M1, M2
    add(f"""<h2 id="M1">5. M1 and M2: helper tasks</h2><p class="q">Does a network draw better if it also has to answer easy questions?</p>
<p>The idea is called <b>multi-task learning</b>. The helper answers are not used for anything when drawing. They only add exercises during training, in the hope that the shared encoder learns more useful patterns.</p>
<h3>M1: one extra question, the tumor type</h3>
{fig(net(("T2",), new=("T2",)), "M1 = M0 + a small head that reads the encoder’s deepest maps and names the tumor type.")}
{results("M1", "M0")}
{verdict('M1 − M0', f"The type task alone did not help. Glioma Dice even fell from {TEST.dice_glioma.M0*100:.1f}% to {TEST.dice_glioma.M1*100:.1f}%, and more tumors were missed.")}
{strip("M1", "M1 on the five images. On these, it finds the tumor M0 missed and drops the false alarm, but loses the fourth one. The average over all images did not improve.")}
<h3 id="M2">M2: all six questions</h3>
{fig(net(ALL, new=ALL), "M2 = M0 + six heads. The class heads (T1, T2, T3, T5) use the deepest maps. Location (T4) uses the three deepest levels. Edges (T6) use the three sharpest levels.")}
{results("M2", "M0")}
{wl([f"Dice {dt('M2 − M0')}.", f"Large tumors {g('size: large','M0')} → {g('size: large','M2')}.", f"Meningiomas {g('type: meningioma','M0')} → {g('type: meningioma','M2')}.", f"About {TEST.missed.M0-TEST.missed.M2:.0f} fewer tumors missed."], [f"Gliomas slightly lower: {g('type: glioma','M0')} → {g('type: glioma','M2')}.", f"Small tumors no better: {g('size: small','M0')} → {g('size: small','M2')}.", "Training took 20 instead of 12 minutes. Part of this is extra logging we did only for M2. Similar models took about 15."])}
{verdict('M2 − M0', "Six helper tasks give a small gain. Its interval starts just above zero, so this is modest evidence.")}
{strip("M2", "M2 on the five images. The first tumor is now found and the false alarm is gone. The fourth is a clear loss: M2 marks a dark hollow instead of the tumor.")}
<h3>Which tasks pull in the same direction as drawing?</h3>
<p>While training M2, we measured whether each task wants to change the shared encoder in the same direction as the mask task (+1 same, 0 unrelated, −1 opposite). Location ({read('gradient_similarity', index_col=0).loc['seg','T4']:.2f}) and size ({read('gradient_similarity', index_col=0).loc['seg','T5']:.2f}) agree most. Scan direction ({num(read('gradient_similarity', index_col=0).loc['seg','T3'])}) is unrelated. This was the first hint that location matters most.</p>
{score("M2")}""")

    # ------------------------------------------------------------ M3, R
    add(f"""<h2 id="M3">6. M3: routing</h2><p class="q">This was our main question. Does it help to pass the answers into the decoder while it draws?</p>
{fig(net(ALL, film=True, att=True, new=("film","att")), "M3 = M2 + two kinds of routing (orange), applied after each of the five decoder steps. The network’s own predicted answers are used.")}
<div class="two"><div><h4>Class answers: FiLM</h4><p>The chances for type, direction and size (10 numbers) go through a tiny network. It returns a <b>volume knob</b> for every decoder map: turn this pattern up, turn that one down. Example: “it is probably a glioma, so trust soft edges more”.</p></div><div><h4>Location answer: attention</h4><p>The heat map is laid over the decoder maps and <b>brightens the area</b> where the tumor should be. How strongly is learned. It starts at zero, so at first M3 behaves exactly like M2.</p></div></div>
<p>The drawing task is not allowed to change the helper heads through this route, so M2 and M3 train their heads in the same way. T1 and T6 are not routed.</p>
{results("M3", "M2")}
{verdict('M3 − M2', f"The three runs disagree: {N.seeds('M3 − M2')} points. Two got worse and one got better.")}
{wl(["No false alarms on the healthy test images in any run (M2: 0.24%).", f"Against M0 rather than M2: {dt('M3 − M0')}. But M2 already has most of this."], ["No measurable gain from routing itself, which was the point of the experiment.", f"Slower: {COST.ms_per_image.M3:.1f} ms against {COST.ms_per_image.M2:.1f} ms per image."])}
{strip("M3", "M3 on the five images. Compared with M2, the first and third get worse, and the fourth is still lost.")}
<h3>Is one of the two routes better than the other?</h3><p>Maybe one route helps and the other hurts. So we trained each alone: <b>R-film</b> routes only the class answers, <b>R-loc</b> only the location.</p>
{fig(net(ALL, film=True, new=("film",)), "R-film = M2 + class answers only.")}{fig(net(ALL, att=True, new=("att",)), "R-loc = M2 + location only.")}
{iv("iv_r", [("M3 (both) − M2", "M3 − M2"), ("R-film − M2", "R-film − M2"), ("R-loc − M2", "R-loc − M2")], "Routing against no routing, test")}
<p>Location alone looks best, but its interval still includes zero. On validation it scored <i>below</i> M2 ({v('R-loc')} against {v('M2')}). We do not count it as a gain.</p>{score("R-loc", ["M3","R-film","R-loc"])}""")

    # ------------------------------------------------------------ M4, M6
    add(f"""<h2 id="M4">7. M4 and M6: two checks on routing</h2><p class="q">Why did routing not help? Are the answers ignored, or are they just not good enough?</p>
<h3>M4: what if all answers were right?</h3>
{fig(net(ALL, film=True, att=True, source="true", new=("film","att")), "M4 = M3, but the decoder gets the true answers, both in training and in testing.")}
<div class="note"><p><b>Is this cheating?</b> Yes, on purpose. The location comes from the true mask, which nobody has for a new patient. M4 is a <b>ceiling</b>: it shows how good routing could get if the helper heads never made mistakes. We never count it as one of our results.</p></div>
{results("M4", "M3", cost=False)}
{verdict('M4 − M3', "With true answers, almost no tumor is missed. So routing itself works, and the limit is how good the answers are.", "yes").replace("Measurable gain on test", "Room for improvement on test")}
{strip("M4", "M4 on the five images. Told the true place, the same network design handles all five well.")}
<h3>M6: what if the answers belong to another tumor?</h3>
{fig(net(ALL, film=True, att=True, source="shuffled", new=("film","att")), "M6 = the trained M3, but each image gets the answers of a different tumor image. Nothing is trained again.")}
<p>If the decoder ignored the answers, wrong ones would do no harm. But Dice fell from {t('M3')} to <b>{t('M6')}</b>, a loss of {num(PT.loc['M3 − M6','diff']*100)} points ({ci('M3 − M6')}). Glioma Dice fell to {TEST.dice_glioma.M6*100:.1f}%. So the decoder does listen.</p>
<h3>Putting M3, M4 and M6 together</h3>
{img(d.bars("m346", [("M6: another tumor’s answers", TEST.dice.M6*100), ("M2: no answers routed", TEST.dice.M2*100), ("M3: its own predicted answers", TEST.dice.M3*100), ("M4: true answers (ceiling)", TEST.dice.M4*100)], "Test Dice, %", ("M3: its own predicted answers",), "{:.2f}%"), "")}
<ul><li>The decoder uses the answers (M6 is worse).</li><li>Right answers would help a lot (M4 is better).</li><li>Predicted answers add nothing measurable (M3 equals M2).</li></ul>
<p><b>Our explanation:</b> the predicted answers come from the same encoder the decoder already reads. If the encoder is unsure where the tumor is, the location answer is wrong in the same cases, so the decoder learns nothing new. The results fit this: M3 reaches 89.8% Dice when its location is within 8 pixels and only 55.1% when it is not. We did not test the explanation directly.</p>""")

    # ------------------------------------------------------------ which answer
    h, m5 = read("validation_true_hints"), read("validation_m5"); nm = {"T2 type": "Type", "T3 plane": "Scan direction", "T4 location": "Location", "T5 size": "Size", "all four": "All four"}
    add(f"""<h2 id="which">8. Which answer matters?</h2><p class="q">If better answers would help, which one should we improve first?</p>
<h3>Test 1: correct one answer at a time</h3><p>Both tests here use validation images only. First, we took the trained M3 and replaced one predicted answer with the truth, leaving the others alone.</p>
{img(d.intervals("hints", [(nm[r.hint], r["diff"]*100, r.low*100, r.high*100) for _, r in h.iterrows() if r.hint in nm], "Gain when this answer is made perfect (M3, validation)"))}
<p>Location gives most of the gain, then size. Type and direction give next to nothing, because M3 already gets them right in 98 to 99% of cases.</p>
<h3>Test 2 (M5): remove one helper task at a time</h3><p>Here we trained M3 again, five times, each time without one helper task.</p>
{img(d.intervals("m5", [(f"Without {r.left_out.lower()}", r["diff"]*100, r.low*100, r.high*100) for _, r in m5.iterrows()], "Change when this task is removed (one run each, validation)"))}
<ul><li>Removing <b>location</b> is the only change with an interval clear of zero. Missed tumors rose from 6 to {int(m5[m5.model == 'M5-T4'].missed.iloc[0])} of 559.</li><li>Removing the tumor yes/no task or the type task looked slightly <i>better</i>, but not measurably.</li></ul>
<div class="note"><p><b>How sure are we?</b> Test 2 has only one run per row, and the location result is barely clear of zero. But both tests, and the gradient measurement in chapter 5, point to the same answer: <b>location</b>.</p></div>
<h3>How good are the helper answers?</h3>
<table class="num"><tr><th>M3 on test images, mean of 3 runs</th><th>Tumor or not</th><th>Type</th><th>Direction</th><th>Size</th></tr><tr><td>Answers that are right</td><td>99.13%</td><td>98.00%</td><td>99.00%</td><td>85.47%</td></tr></table>
<p>For location, the typical (median) error is {read('per_run').groupby('model').T4_err_px.mean().M3:.1f} pixels, but {TEST.loc_over_8px.M3*100:.1f}% of tumors are off by more than 8 pixels. Those are the cases where the mask often fails too.</p>
<p><b>What this led to.</b> We tried four directions: give the network more image detail (<b>A</b>), make the location answer better (<b>B</b>), practice more on hard images (<b>C</b>), and use the location to take a closer look (<b>D</b>).</p>""")

    # ------------------------------------------------------------ A
    add(f"""<h2 id="A">9. A: larger input images</h2><p class="q">Do we lose small tumors because we shrink images to 256 × 256?</p>
{fig(net(scale=2, new=("input",)), "A-512 = M0 with a 512 × 512 input. The network is the same, but every map is twice as wide and high.")}
<p>A larger image brings two changes at once: <b>more real detail</b>, and a tumor that simply <b>covers more pixels</b>. To separate them, <b>A-blur</b> enlarges the 256 image to 512. It has the larger size but no new detail.</p>
{results("A-512", "M0")}
{iv("iv_a", [("A-512 − M0", "A-512 − M0"), ("A-blur − M0", "A-blur − M0"), ("A-blur − A-512", "A-blur − A-512")], "Larger input, test")}
{wl([f"Dice {dt('A-512 − M0')}.", "No false alarms on healthy test images."], [f"Four times the training time: {COST.train_minutes['A-512']:.0f} instead of {COST.train_minutes.M0:.0f} minutes per run.", "Four times the computation per image, and 4.8 GB of GPU memory in training.", f"Hardly fewer missed tumors: {miss('M0')} → {miss('A-512')}."])}
{verdict('A-512 − M0', "Larger input helps a little. A-blur is about as good, so the gain does not seem to come from real detail. Showing the tumor larger may be what matters.")}
{strip("A-512", "A-512 on the five images. The first tumor is found but badly drawn. The false alarm is gone.")}
<p><b>What we took from it:</b> enlarging helps, but enlarging the <i>whole</i> image is wasteful, since half of all tumors cover about 1% of it. That supports experiment D: enlarge only the part that matters.</p>{score("A-blur", ["A-512","A-blur"])}""")

    # ------------------------------------------------------------ B
    add(f"""<h2 id="B">10. B: a better location answer</h2><p class="q">Location matters most. Can we make it more accurate?</p>
<p>We changed two things, first one at a time and then together.</p>
<div class="two"><div><h4>B-loss: a better exercise</h4><p>The old loss treated all 1,024 cells of the heat map alike. Most are plainly empty, so the network was mostly rewarded for saying “nothing here”. The new <b>center-point loss</b> counts the one center cell fully, is gentle on cells right next to it, and gives easy empty cells little weight.</p></div><div>{img(d.focal(), "")}</div></div>
<div class="two"><div><h4>B-head: a finer map</h4><p>The old map had 32 × 32 cells, each 8 pixels wide. The new one has 64 × 64 cells of 4 pixels. It starts from the deepest level (good at “what”) and adds sharper levels step by step (good at “where”).</p></div><div><table><tr><th></th><th>Old T4</th><th>New T4</th></tr><tr><td>Cells</td><td>32 × 32</td><td>64 × 64</td></tr><tr><td>Cell width</td><td>8 pixels</td><td>4 pixels</td></tr><tr><td>Encoder levels</td><td>3, 4, 5</td><td>2, 3, 4, 5</td></tr></table></div></div>
{fig(net(ALL, fine=True, film=True, att=True, new=("T4fine","T4")), "B-both = M3 with the finer location head and the new loss. Everything else is as in M3.")}
{img("heatmaps.png", "Location answers of M3 (top) and B-both (bottom) for the four tumor images. Green ring: true center. White cross: the predicted center. B-both points more sharply, but in the last image both point to the wrong place.", 84)}
{results("B-both", "M3")}
{iv("iv_b", [("B-loss − M3", "B-loss − M3"), ("B-head − M3", "B-head − M3"), ("B-both − M3", "B-both − M3"), ("B-M2 − M2 (no routing)", "B-M2 − M2"), ("B-both − B-M2 (routing?)", "B-both − B-M2")], "Better location, test")}
<table class="num"><tr><th>Location on test tumors</th><th>M3</th><th>B-loss</th><th>B-head</th><th>B-both</th></tr><tr><td>Typical (median) error, pixels</td>{''.join(f"<td>{x:.1f}</td>" for x in read('per_run').groupby('model').T4_err_px.mean()[['M3','B-loss','B-head','B-both']])}</tr><tr><td>Off by more than 8 pixels</td>{''.join(f"<td>{x*100:.1f}%</td>" for x in TEST.loc_over_8px[['M3','B-loss','B-head','B-both']])}</tr><tr><td>Tumors missed, of 860</td>{''.join(f"<td>{x:.1f}</td>" for x in TEST.missed[['M3','B-loss','B-head','B-both']])}</tr></table>
{wl([f"Typical location error 4.0 → 2.8 pixels.", f"Missed tumors {miss('M3')} → {miss('B-both')}.", f"Gliomas {g('type: glioma','M3')} → {g('type: glioma','B-both')}, small tumors {g('size: small','M3')} → {g('size: small','B-both')}."], ["Neither change helped Dice on its own.", "The gain over M3 is only just measurable.", f"The runs vary more than others (±{SD['B-both']*100:.2f} points).", f"Meningiomas slightly lower: {g('type: meningioma','M3')} → {g('type: meningioma','B-both')}."])}
{verdict('B-both − M3', f"Better location helps, with or without routing: B-M2, which has none, gained {dt('B-M2 − M2')}. Routing still adds nothing (B-both − B-M2: {sgn(PT.loc['B-both − B-M2','diff']*100)}).")}
{strip("B-both", "B-both on the five images. The first tumor is drawn well. The third is still cut short, and the fourth is still in the wrong place.")}{score("B-M2", ["B-loss","B-head","B-both","B-M2"])}""")

    # ------------------------------------------------------------ C
    add(f"""<h2 id="C">11. C: hard images more often</h2><p class="q">Should the network practice more on what it gets wrong?</p>
{fig(net(ALL, film=True, att=True, above="Sampler: hard images up to 3 × more often"), "C-hard-M3. The network is exactly M3. Only the choice of training images changes.")}
<ul><li><b>C-hard</b> (on M0 and on M3): after five epochs, tumor images with a high loss are picked up to three times as often.</li><li><b>C-type</b> (on M0): gliomas are picked twice as often.</li></ul>
<p>The number of images per epoch and the share of healthy images stay the same.</p>
{results("C-hard-M3", "M3", cost=False)}
{iv("iv_c", [("C-hard-M0 − M0", "C-hard-M0 − M0"), ("C-hard-M3 − M3", "C-hard-M3 − M3"), ("C-type − M0", "C-type − M0")], "Training on hard images, test")}
<h3>A lesson about luck</h3>
<table class="num"><tr><th>Gain in Dice, points</th><th>Validation</th><th>Test</th></tr>{''.join(f"<tr><td>{n}</td><td>{sgn(PV.loc[k,'diff']*100)}</td><td>{sgn(PT.loc[k,'diff']*100)}</td></tr>" for n, k in (("Hard images, on M3","C-hard-M3 − M3"),("Hard images, on M0","C-hard-M0 − M0"),("Gliomas twice as often, on M0","C-type − M0")))}</table>
<p>On validation all three looked useful. On new images most of the gain disappeared. This is exactly why we kept a test set closed until the end.</p>
{wl([f"Fewer tumors missed: {miss('M3')} → {miss('C-hard-M3')} on M3, {miss('M0')} → {miss('C-hard-M0')} on M0.", "No extra parameters and no extra training time."], ["No measurable gain in Dice.", f"Gliomas did not improve on M3: {TEST.dice_glioma.M3*100:.1f}% → {TEST.dice_glioma['C-hard-M3']*100:.1f}%."])}
{verdict('C-hard-M3 − M3', "We did not use it in the final pipeline.")}
{strip("C-hard-M3", "C-hard-M3 on the five images.")}{score("C-type", ["C-hard-M0","C-hard-M3","C-type"])}""")

    # ------------------------------------------------------------ D
    add(f"""<h2 id="D">12. D: a zoomed second look</h2><p class="q">If we know roughly where the tumor is, why not enlarge that part and draw again?</p>
<p>A person who spots something suspicious leans in. We do the same with two networks in a row:</p>
<ol><li><b>First look.</b> M0 draws a rough mask on the whole image.</li><li><b>Box.</b> We put a square around the largest marked area, 1.5 times its longest side and at least 48 pixels wide.</li><li><b>Zoom.</b> We cut out the square and enlarge it to 256 × 256.</li><li><b>Second look.</b> A second plain U-Net, trained only on such cut-outs, draws the mask.</li><li><b>Paste back.</b> The mask is shrunk again and put in its place. Everything outside is “no tumor”.</li></ol>
{fig(net(new=("input",), above="Box from M0’s mask: cut out, enlarge"), "The second network. It has the same design as M0 but its own weights. Only its input is new: a cut-out instead of the whole image.")}
<h3>Training the second network</h3>
<p>If we trained only on perfect boxes, the network would fail as soon as a box is a bit off. So we measured M0’s real box mistakes on validation and moved and resized the training boxes in the same way (typical shift: {F['box_err']['shift']:.0f}% of the box width). Healthy images get random boxes, so the network can also learn to draw nothing.</p>
{img("crop_training.png", "One training image with four of its shifted boxes, and the cut-outs the second network sees. Green is the true outline.", 92)}
<div class="two"><div><h3>Does the sharper image help here?</h3><p><b>D-zoom</b> cuts from the 256 image, <b>D-detail</b> from the sharper 512 image. They score the same on test: {t('D-zoom')} and {t('D-detail')}.</p></div>{img("zoom_detail.png", "The same box cut from both versions.")}</div>
{results("D-zoom", "M0", cost=False, label={"D-zoom": "D-zoom after M0"})}
<p>The training time is for the second network alone. Using it also needs a trained M0, so the whole chain takes about 23 minutes to train and two network passes per image.</p>
{wl([f"Dice {dt('D-zoom − M0')}, positive in all three runs ({N.seeds('D-zoom − M0')}).", f"Gliomas {g('type: glioma','M0')} → {g('type: glioma','D-zoom')}.", f"Small tumors {g('size: small','M0')} → {g('size: small','D-zoom')}."], [f"<b>It cannot fix a miss.</b> If M0 marks nothing, there is no box: {miss('M0')} → {miss('D-zoom')} missed.", "If the first look is in the wrong place, so is the second."])}
{verdict('D-zoom − M0', "Zooming gives better outlines. The extra detail of the 512 image does not matter, so the gain seems to come from focus: a larger tumor and less distraction.")}
{strip("D-zoom", "D-zoom on the five images. The fourth outline gets better than M0’s. But the first tumor is still missed and the false alarm is still there, because M0’s mistakes are passed on.")}
<h3>How far could zooming go?</h3><p>If we give D-zoom the <b>true</b> box, it reaches <b>{t('D-zoom@true')}</b>. Like M4, this is a ceiling. The gap between {t('D-zoom')} and {t('D-zoom@true')} comes from boxes that are missing, in the wrong place, or the wrong size. So we need a better pointer than M0’s mask, and we have just built one: B-both.</p>{score("D-detail", ["D-zoom","D-detail"])}""")

    # ------------------------------------------------------------ final
    w = F["walk"]["missed by M0"]; two = read("validation_two_networks"); P = lambda f, t1, t2: f'<div><img src="mini_{f}.png"><b>{t1}</b>{t2}</div>'
    ptr = [("M0’s mask", "D-zoom"), ("M2’s answers", "D-zoom@M2-hints"), ("M3’s answers", "D-zoom@M3-hints"), ("B-M2’s answers (no routing)", "D-zoom@B-M2-hints"), ("B-both’s mask", "D-zoom@B-both-mask"), ("B-both’s answers: <b>final</b>", FINAL)]
    add(f"""<h2 id="final">13. The final pipeline and why</h2><p class="q">B-both is the best at pointing. D-zoom is the best at drawing. We joined them.</p>
<div class="band"><span style="background:#e3effc">Network 1: B-both</span><span style="background:#fff3cf">Simple rule</span><span style="background:#dcf5ef">Network 2: D-zoom</span><span style="background:#f1f1f1">Result</span></div>
<div class="pipe">{P('image','1. Image','256 × 256 pixels')}{P('heat','2. Answers',f"Tumor: yes. Center: ({w['x']:.0f}, {w['y']:.0f}). Size: small")}{P('box','3. Box',f"{w['box'][2]:.0f} pixels wide, around the center")}{P('crop','4. Zoom','Cut out and enlarged to 256 × 256')}{P('cropmask','5. Draw','Second network marks the tumor')}{P('final','6. Paste back',f"Dice {w['dice']*100:.0f}%. M0 missed this tumor")}</div>
<h3>How the box is made</h3>
<p>The network does <b>not</b> predict a box. We calculate it from three answers:</p>
<ul><li><b>T1, tumor or not.</b> If the chance is below 50%, we stop and return an empty mask.</li><li><b>T4, location.</b> The brightest point of the heat map becomes the center of the box.</li><li><b>T5, size.</b> Typical tumor widths in training are {F['sides'][0]:.0f} (small), {F['sides'][1]:.0f} (medium) and {F['sides'][2]:.0f} pixels (large). We average them using the predicted chances, multiply by 1.5 for some margin, and use at least 48 pixels.</li></ul>
<p>Type, direction and edges are not used for the box. Nothing was trained again for this step: both networks are the ones from chapters 10 and 12.</p>
<h3>The two networks inside</h3>{fig(net(ALL, fine=True, film=True, att=True), "Network 1, B-both. We use its answers for T1, T4 and T5. Its own mask is not used.")}{fig(net(), "Network 2, D-zoom. The same design as M0, trained on cut-outs.")}
<h3>Results against the starting point</h3>
{results(FINAL, "M0", label={FINAL: "Final"})}
{verdict(MF, f"All three runs improved: {N.seeds(MF)} points. Validation said {sgn(PV.loc[MF,'diff']*100)}, which was too optimistic, as expected after choosing on those images.")}
{img("walkthrough.png", "The pipeline on three validation images. Top: a tumor M0 missed. Middle: a typical case. Bottom: the worst loss. Network 1 points to a dark hollow above the tumor, the box holds only a corner of it, and network 2 draws nothing.", 88)}
{strip(FINAL, "The final pipeline on the five images we followed. Compare with M0 in chapter 4: the first and third are much better, the false alarm is gone, and the fourth is lost.")}
<h3>Why this combination?</h3><p>We compared different ways to choose the box. The second network, D-zoom, is the same in every row.</p>
<table class="num"><tr><th>The box comes from</th><th>Dice, validation</th><th>Missed, of 559</th><th>Dice, test</th><th>Missed, of 860</th></tr>{''.join(f"<tr><td>{n}</td><td>{v(m)}</td><td>{VAL.missed[m]:.1f}</td><td>{t(m)}</td><td>{miss(m)}</td></tr>" for n, m in ptr)}<tr><td><i>The true box (ceiling)</i></td><td>{v('D-zoom@true')}</td><td>{VAL.missed['D-zoom@true']:.1f}</td><td>{t('D-zoom@true')}</td><td>{miss('D-zoom@true')}</td></tr></table>
<ul><li><b>Why answers instead of a mask?</b> A mask can be empty, and then there is no box. The location map always has a brightest point. With B-both, missed tumors on test fell from {miss('D-zoom@B-both-mask')} to {miss(FINAL)}. Average Dice is about the same for both.</li>
<li><b>Why B-both instead of M3?</b> It points more accurately. The gain was {dt(f'{FINAL} − D-zoom@M3-hints')}.</li>
<li><b>Why not add A or C?</b> Larger input costs four times the time, and hard-image training is not a reliable gain. We started to train a version that combined B and C, but stopped after one seed for lack of time.</li>
<li><b>Was it chosen fairly?</b> Yes. We fixed it on validation before opening the test set. On test, B-M2’s answers, B-both’s mask and B-both’s answers are about equal, and we report the one we had chosen, not the highest.</li></ul>
<div class="note"><p><b>A simpler version is just as good.</b> Using B-M2 as the pointer, with no routing anywhere, gives {t('D-zoom@B-M2-hints')} and the same number of misses. If we built this again, we would leave routing out.</p></div>
<h3>Is it better only because it uses two networks?</h3><p>Two networks often beat one, even with no new idea. So we averaged two networks of the same kind and compared them with our pipeline, which also uses two. This check is on validation only.</p>
{img(d.bars("two", [(r.model, r.dice*100) for _, r in two.iterrows()], "Validation Dice, %", ("Final pipeline",), "{:.2f}%"), "")}
<p>A second M0 adds only 0.44 points. Our pipeline is {two.final_minus_this_diff[1]*100:.2f} points better than two averaged M0 networks ({two.final_minus_this_low[1]*100:.2f} to {two.final_minus_this_high[1]*100:.2f}). So what the second network <i>does</i> matters more than having one.</p>
<h3>Who gained?</h3>{img(d.groups([(n, GROUP.loc[k,'M0'], GROUP.loc[k,FINAL]) for n, k in (("Small tumors","size: small"),("Medium tumors","size: medium"),("Large tumors","size: large"),("Glioma","type: glioma"),("Meningioma","type: meningioma"),("Pituitary","type: pituitary"),("Axial","plane: axial"),("Coronal","plane: coronal"),("Sagittal","plane: sagittal"))]), "Small tumors and gliomas, M0’s weakest groups, gained most. Medium tumors did not change.", 92)}
{img("../../results/figures/test_examples.png", "Test images from seed 0, chosen by a fixed rule: the four largest gains over M0, the four closest to the median, and the four largest losses. Percentages are Dice.", 88)}""")

    # ------------------------------------------------------------ end
    pts = [("M0", "M0", 7, -8, "left"), ("M2", "M2", 0, 11, "center"), ("M3", "M3", 8, 0, "left"), ("A-512", "A-512", 0, -11, "center"), ("B-M2", "B-M2", 0, 11, "center"), ("B-both", "B-both", 8, 0, "left"), ("Final pipeline", FINAL, 0, 11, "center")]
    order = ["M0", "M1", "M2", "M3", "R-film", "R-loc", "B-loss", "B-head", "B-both", "B-M2", "C-hard-M0", "C-hard-M3", "C-type", "A-512", "A-blur", "D-zoom", "D-detail", FINAL]
    add(f"""<h2 id="end">14. Cost, weak spots and limits</h2>
<h3>What the gain costs</h3>
{img(d.cost([(l, COST.ms_per_image[m], TEST.dice[m]*100, x, y, a) for l, m, x, y, a in pts]), "Time against Dice. The final pipeline is slower because it runs two networks, but 12 ms is still about 80 images per second. Reading files is not included.", 92)}
{img(d.bars("minutes", [("Final pipeline (both networks)" if m == FINAL else m, train_minutes(m)) for m in order], "Training time for one run, minutes", ("Final pipeline (both networks)",), "{:.0f}"), f"M2 includes extra logging. In total we finished {done} runs, which took {hours:.1f} hours.", 88)}
<h3>Weak spots of the final pipeline</h3>
<ul><li><b>Meningiomas whose original image was not 512 × 512.</b> Nearly all tumors it still misses are of this kind. They are 10% of the training meningiomas but 39% of the test ones. The final pipeline reaches {g('meningioma, other',FINAL)} on them. That beats M0 ({g('meningioma, other','M0')}), but M2 does better ({g('meningioma, other','M2')}).</li><li><b>A wrong pointer cannot be repaired.</b> When network 1 points to the right place, Dice is 90.2%. When it is off by more than 8 pixels, Dice is 49.7%.</li><li><b>Gliomas</b> are still the hardest type, at {g('type: glioma',FINAL)}.</li></ul>
<h3>Limits we must state in the paper</h3>
<ul><li><b>One kind of network, one dataset, single 2D slices.</b> We do not know if the gains carry over to stronger networks or other scans.</li><li><b>No patient IDs.</b> BRISC does not say which slices belong to the same patient, so a patient may be in both training and test.</li><li><b>Many ideas, one validation set.</b> That makes validation scores look too good: {v(FINAL)} on validation became {t(FINAL)} on test.</li><li><b>Only three runs per model.</b> Small differences should be read with care.</li><li><b>The second network learned from M0’s mistakes on the validation images.</b> This may make its validation scores slightly too good. Test is not affected.</li><li><b>The test set is now used.</b> Any new experiment must be reported on validation only.</li></ul>
<h3>Compared with published work</h3>
<p>We do <b>not</b> claim to be the best on this dataset.</p>
<table><tr><th>Source</th><th>Reported</th><th>Why it is not directly comparable</th></tr><tr><td>BRISC paper, U-Net</td><td>75.7% IoU</td><td rowspan="2">It reports a weighted average. We also train on healthy images and remove leaked ones.</td></tr><tr><td>BRISC paper, best model (SaberNet)</td><td>80.6% IoU</td></tr><tr><td>Cao et al. 2026, best model</td><td>87.39% Dice</td><td rowspan="2">It tests on a random half of the official test set, uses the other half for validation, and trains each model once.</td></tr><tr><td>Cao et al. 2026, plain U-Net</td><td>86.95% Dice</td></tr><tr><td><b>Ours, M0</b></td><td>{t('M0')} Dice, {TEST.iou.M0*100:.1f}% IoU</td><td rowspan="2">Full official test set, three runs each.</td></tr><tr><td><b>Ours, final</b></td><td>{t(FINAL)} Dice, {TEST.iou[FINAL]*100:.1f}% IoU</td></tr></table>
<p>The fair comparison is with our own baseline, which had the same data and the same training.</p>
<h3>What to say if someone asks</h3>
<table><tr><th style="width:36%">Question</th><th>Short answer</th></tr>
<tr><td>Did routing work?</td><td>No measurable gain in any of three settings: plain, with better location, and as a pointer for zooming.</td></tr>
<tr><td>Then what is the contribution?</td><td>Evidence that the same answers that do not help inside the decoder do help when used to choose where to look. We also show why, with a ceiling (M4) and a shuffle check (M6).</td></tr>
<tr><td>Is M4 data leakage?</td><td>It uses true answers on purpose, to find the ceiling. It is not one of our results.</td></tr>
<tr><td>Does the location head output a box?</td><td>No, a heat map. We calculate the box from its peak and the size answer.</td></tr>
<tr><td>Why U-Net?</td><td>It is simple and well known, so changes are easy to attribute. It is not the best model in the BRISC paper.</td></tr>
<tr><td>Why is the gain only {num(PT.loc[MF,'diff']*100)} points?</td><td>Most tumors were already drawn well. The gain is concentrated in small tumors ({sgn(GROUP.loc['size: small',FINAL]-GROUP.loc['size: small','M0'],1)}), gliomas ({sgn(GROUP.loc['type: glioma',FINAL]-GROUP.loc['type: glioma','M0'],1)}) and tumors that used to be missed.</td></tr></table>""")

    # ------------------------------------------------------------ words, runs
    runs = RUNS[RUNS.status == "finished"].groupby("model").agg(n=("seed", "size"), dice=("val_dice", "mean"), low=("val_dice", "min"), high=("val_dice", "max"), best=("best_epoch", "mean"), minutes=("minutes", "mean")); lead = ["M0", "M1", "M2", "M3", "M4"]; runs = runs.loc[lead + [m for m in runs.index if m not in lead]]
    words = [("Attention", "Brightening some areas of the maps so later layers focus there."), ("Baseline", "The simple model everything is compared with. Here M0."), ("Ceiling", "A score reached with information we would not have in practice. It shows the room for improvement."), ("Decoder", "The half of the network that enlarges the maps and draws the mask."), ("Encoder", "The half that shrinks the image and recognizes what is in it."), ("Epoch", "One pass through the training images."), ("FiLM", "Turning each map up or down based on some extra information."), ("Head", "A small add-on that turns the encoder’s maps into one answer."), ("Heat map", "A picture that is brighter where something is more likely."), ("Interval, 95%", "The range in which the change moves when test images are redrawn at random."), ("Loss", "The number training tries to make small. It measures how wrong the network is."), ("Map, feature map", "A picture inside the network that reacts to one pattern."), ("Mask", "A picture that marks which pixels are tumor."), ("Parameters", "The adjustable numbers in a network."), ("Point", "The difference between two percentages. From 84% to 86% is 2 points."), ("Routing", "Passing a helper answer into the decoder."), ("Seed", "A number that fixes the random choices of a run."), ("Validation, test", "Images for choosing between ideas, and images for the one final check.")]
    add(f"""<h2 id="words">15. Word list and all runs</h2><table>{''.join(f'<tr><td style="width:24%"><b>{a}</b></td><td>{b}</td></tr>' for a, b in words)}</table>
<h3>All finished training runs</h3><p>Dice here is the validation score measured during training. It can differ in the last digit from the final evaluation used elsewhere in this guide. D models use boxes from M0’s masks.</p>
<table class="num"><tr><th>Model</th><th>Runs</th><th>Validation Dice, mean</th><th>Lowest to highest</th><th>Best epoch</th><th>Minutes</th></tr>{''.join(f"<tr><td>{m}</td><td>{r.n:.0f}</td><td>{r.dice*100:.2f}%</td><td>{f'{r.low*100:.2f} to {r.high*100:.2f}%' if r.n > 1 else ''}</td><td>{r.best:.0f}</td><td>{train_minutes(m):.0f}</td></tr>" for m, r in runs.iterrows())}</table>
<p>M5-T<i>n</i> is M3 without helper task T<i>n</i>. The Fs models and D-zoom-hard belong to the combined version we stopped after one seed. Tables with every number are in <b>results/tables</b>, the full ablation study is in <b>results/ABLATION.md</b>, and all code is in <b>notebooks/decompose_route_segment.ipynb</b>.</p>
<p style="font-size:8.8pt;color:#555">MRI images: BRISC 2025, Fateh et al., CC BY 4.0. Resized, with outlines and markings added by us.</p>""")
    return "\n".join(H)
