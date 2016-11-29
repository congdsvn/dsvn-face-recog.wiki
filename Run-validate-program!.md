Run validate program!
=====

## 1. Run sample
    python validate_on_lfw.py ~/workspace/datasets/lfw/lfw_mtcnnpy_160 ~/workspace/facenet/models/
    validate_on_lfw.py: program
    datasets/lfw/lfw_mtcnnpy_160: dataset have aligned
    facenet/models: model download from website
    
### More input:
```
lfw_dir: Path to the data directory containing aligned LFW face patches. datasets/lfw/lfw_mtcnnpy_160
lfw_batch_size: Number of images to process in a batch in the LFW test set. Default = 100
model_dir: Directory containing the metagraph (.meta) file and the checkpoint (ckpt) file containing model parameters
lfw_nrof_folds: Number of folds to use for cross validation. Mainly used for testing. Default = 10
lfw_pairs: The file containing the pairs to use for validation. Default = ../data/pairs.txt
```

### Input pairs file: ../data/pairs.txt
Abel_Pacheco	1	4: 2 picture of 1 person named `Abel_Pacheco` with lasts file at 1 and 4.
```
~/workspace/datasets/lfw/lfw_mtcnnpy_160/Abel_Pacheco/Abel_Pacheco_0001.png
~/workspace/datasets/lfw/lfw_mtcnnpy_160/Abel_Pacheco/Abel_Pacheco_0004.png
```

Jiang_Zemin	4	Michelangelo_Antonioni	1: 2 picture of 2 people named `Jiang_Zemin` and `Michelangelo_Antonioni` with lasts file at 4 and 1.
```
~/workspace/datasets/lfw/lfw_mtcnnpy_160/Jiang_Zemin/Jiang_Zemin_0004.png
~/workspace/datasets/lfw/lfw_mtcnnpy_160/Michelangelo_Antonioni/Michelangelo_Antonioni_0001.png
```

### Start with load model
    meta_file, ckpt_file = facenet.get_model_filenames(os.path.expanduser(args.model_dir))
    facenet.load_model(args.model_dir, meta_file, ckpt_file)
We have 6.000 pairts pictures (12.000 picture) in ../data/pairs.txt with same person `TRUE` and differen person `FALSE`

## 2. Diagram from image to tensor

### Load model
```
meta_file, ckpt_file = facenet.get_model_filenames(os.path.expanduser(args.model_dir))
 facenet.load_model(args.model_dir, meta_file, ckpt_file)
```

### Get input and output tensors
input: 
```
images_placeholder = tf.get_default_graph().get_tensor_by_name("input:0")
image_size = images_placeholder.get_shape()[1] = 160 <align 160>
```
output: 
```
embeddings = tf.get_default_graph().get_tensor_by_name("embeddings:0")
embedding_size = embeddings.get_shape()[1] = 1792 <WHY?>
```
### Load batch image (num = 100) and run tensor
```
images = facenet.load_data(paths_batch, False, False, image_size)
feed_dict = { images_placeholder:images } 
emb_array[start_index:end_index,:] = sess.run(embeddings, feed_dict=feed_dict)
```

### Output
    emb_array[12000,1792]

## 3. Validate

From emb_array divide to 2 matrix: 
```
  even: embeddings1=emb_array[6000,1792]
  odd: embeddings2=emb_array[6000,1792]
```
Calculate the distance
```
  diff = np.subtract(embeddings1, embeddings2)
  dist = np.sum(np.square(diff),1)
```
Use KFold to divide 6000 of dist to 2 part
```
  train: 5400
  test: 600
```
Calculate the best threshold with train data
```
  thresholds = np.arange(0, 4, 0.001)
  for threshold_idx, threshold in enumerate(thresholds):
  _, _, acc_train[threshold_idx] = calculate_accuracy(threshold, dist[train_set], actual_issame[train_set])
  best_threshold_index = np.argmax(acc_train)
```
Use bst threshold, calculate the main test data => finish
```
    predict_issame = np.less(dist, threshold)
    tp = np.sum(np.logical_and(predict_issame, actual_issame))
    fp = np.sum(np.logical_and(predict_issame, np.logical_not(actual_issame)))
    tn = np.sum(np.logical_and(np.logical_not(predict_issame), np.logical_not(actual_issame)))
    fn = np.sum(np.logical_and(np.logical_not(predict_issame), actual_issame))
    acc = float(tp+tn)/dist.size
```