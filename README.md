This project implements a character-level Neural Probabilistic Language Model (NPLM) using PyTorch. It's trained on a collection of Paul Graham's essays to learn patterns in the English language and then generates new, plausible-sounding words.

---

## **Table of Contents**

* [Overview](https://github.com/SwarDesai/Neural-Probabilistic-Language-Model#overview)  
* [How It Works](https://github.com/SwarDesai/Neural-Probabilistic-Language-Model#how-it-works)  
* [Model Architecture](https://github.com/SwarDesai/Neural-Probabilistic-Language-Model#model-architecture)  
* [Dataset](https://github.com/SwarDesai/Neural-Probabilistic-Language-Model#dataset)  
* [Results](https://github.com/SwarDesai/Neural-Probabilistic-Language-Model#results)  

---

## **Overview**

This repository contains a Jupyter Notebook that walks through the process of building a simple feed-forward neural network for word generation. The model learns to predict the next character in a sequence based on a fixed-size context of preceding characters (a trigram model, in this case). After training, it can generate novel, English-like words from scratch.

The core components of the project are:

* **Data Preprocessing**: Cleaning and preparing the text data from Paul Graham's essays.  
* **Custom Dataset Class**: Structuring the data into context/target pairs for training.  
* **NPLM Model**: Defining the neural network architecture using PyTorch's nn.Module.  
* **Training Loop**: Training the model to minimize prediction error.  
* **Inference Function**: Generating new words by sampling from the model's output probabilities.

---

## **How It Works**

The process can be broken down into three main stages: data preparation, model training, and word generation.

### **1\. Data Preparation**

First, the raw text from paul\_graham\_essays.txt is loaded and cleaned. This involves:

* Normalizing Unicode characters.  
* Removing non-ASCII characters.  
* Standardizing punctuation and removing extra whitespace, newlines, and numbers.  
* Converting all text to lowercase.

From the cleaned text, a vocabulary of unique characters is created. A TextDataset class then processes the corpus of words. For each word, it creates input-output pairs where the **input (context)** is a sequence of block\_size characters and the **output (target)** is the character that immediately follows.

For example, with a block\_size of 3 and the word "hello", the following pairs are generated:

* ... \-\> h  
* ..h \-\> e  
* .he \-\> l  
* hel \-\> l  
* ell \-\> o  
* llo \-\> .

The . is a special token used for padding the initial context and signaling the end of a word.

### **2\. Model Training**

The model is trained for 10 epochs using the DataLoader to feed batches of context-target pairs. In each step:

1. A batch of contexts is passed to the model to get **logits** (raw prediction scores) for the next character.  
2. The **Cross-Entropy Loss** is calculated between the model's predictions and the actual target characters.  
3. The gradients are computed using **backpropagation**.  
4. The **Adam optimizer** updates the model's weights to minimize the loss.

### **3\. Word Generation**

After training, the generate\_word function can be used to create new words:

1. It starts with an initial context of padding tokens (e.g., ...).  
2. The model predicts the logits for the next character.  
3. These logits are converted into a **probability distribution** using the softmax function.  
4. A new character is **sampled** from this distribution using torch.multinomial.  
5. The context window slides forward, adding the new character and dropping the oldest one.  
6. This process repeats until the model generates the special end token . or a maximum length is reached.

---

## **Model Architecture**

The NPLMModel is a simple feed-forward neural network with three main layers:

1. **Embedding Layer**: nn.Embedding(n\_chars, embedding\_dims)  
   * This layer converts each character's integer index into a dense vector of size embedding\_dims (set to 32). It's essentially a lookup table for character vectors.  
2. **Hidden Layer**: nn.Linear(block\_size \* embedding\_dims, hidden\_dims)  
   * The embedding vectors for the context characters are concatenated and flattened.  
   * This flattened vector is passed through a linear layer to a hidden state of size hidden\_dims (set to 50).  
   * A **tanh activation function** is applied to introduce non-linearity.  
3. **Output Layer**: nn.Linear(hidden\_dims, n\_chars)  
   * The hidden state is passed through a final linear layer, which outputs a logit for each character in the vocabulary.

The total number of trainable parameters in this model is **7,091**.

---

## **Dataset**

The model is trained on the text from **paul\_graham\_essays.txt**.

* **Before Cleaning**: The raw text contains 80 unique characters.  
* **After Cleaning**: The processed text contains **2,757 unique words** and a vocabulary of **27 unique characters** (a-z and the . special token).

---

## **Results**

After 10 epochs of training, the model achieves a final training loss of approximately **2.35**. While the loss is still relatively high, the model is capable of generating plausible, novel words.

Here are 10 sample words generated by the trained model:

1. trapulle  
2. fade  
3. senginasti  
4. noteluding  
5. udust  
6. aphetrones  
7. pading  
8. ejpans  
9. allineriou  
10. covicung

