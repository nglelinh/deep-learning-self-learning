# Deep Learning Course - Comprehensive Learning Path

A comprehensive deep learning course covering fundamental concepts to advanced topics, with hands-on implementations and real-world applications.

## 🎯 Course Overview

This course provides a complete learning path from neural network basics to cutting-edge architectures like Transformers, GANs, and Graph Neural Networks. Each chapter includes theoretical explanations, mathematical foundations, and practical Python implementations.

### 🌟 Key Features

- **26 Comprehensive Chapters** covering all aspects of deep learning, including a dedicated LLM hub
- **Hands-on Python/NumPy implementations** for educational clarity
- **Progressive learning path** from basics to advanced topics
- **Real-world applications** in computer vision, NLP, and beyond
- **Mathematical foundations** with clear explanations
- **Modern architectures** including Transformers and attention mechanisms
- **Optional interview practice track** mapped to Kashani & Ivry, *Deep Learning Interviews* ([arXiv:2201.00650](https://arxiv.org/abs/2201.00650)) — original prompts only; start at lesson **01-98**

## 🧪 Hands-On Debugging Labs (`labs/`)

Want to understand every major Deep Learning architecture by running and stepping through the code in a debugger? Start with **[`labs/README.md`](labs/README.md)** (or lesson **01-97**):

- **12 self-contained pure NumPy + Matplotlib labs** (`lab.ipynb` interactive notebooks + `run.py` debugger scripts) — zero PyTorch/GPU setup friction
- Covers **Perceptron & MLP**, **Mini-Autograd**, **Optimizers & Dropout**, **CNN**, **ResNet & Norm**, **RNN/BPTT**, **LSTM & GRU**, **Attention**, **Mini-GPT Transformer**, **AE & VAE**, **GAN**, and **GNN + Diffusion**
- Every lab includes Vietnamese explanations, tensor-shape traces, VS Code breakpoint guides, numerical gradient checks, and diagnostic plots

```bash
pip install -r labs/requirements.txt
jupyter lab labs/          # Open interactive notebooks (lab.ipynb)
python3 labs/run_all.py    # Run all 12 verification scripts
```

## 📚 Course Structure

### Part I: Foundations (Chapters 00-03)
- **Chapter 00**: Mathematical Prerequisites
- **Chapter 01**: Introduction to Deep Learning
- **Chapter 02**: Neural Networks Fundamentals
- **Chapter 03**: Training Neural Networks (Backpropagation, Gradient Descent)

### Part II: Core Architectures (Chapters 04-08)
- **Chapter 04**: Convolutional Neural Networks (CNNs)
- **Chapter 05**: Recurrent Neural Networks (RNNs)
- **Chapter 06**: LSTM and GRU Networks
- **Chapter 07**: Attention Mechanisms
- **Chapter 08**: Transformers (BERT, GPT architecture)

### Part III: Training Techniques (Chapters 09-10)
- **Chapter 09**: Regularization Techniques (Dropout, Batch Norm)
- **Chapter 10**: Deep Learning Algorithms (Adam, RMSprop, Learning Rate Schedules)

### Part IV: Generative Models (Chapters 11-14)
- **Chapter 11**: Generative Models Introduction
- **Chapter 12**: Autoencoders
- **Chapter 13**: Variational Autoencoders (VAE)
- **Chapter 14**: Generative Adversarial Networks (GANs)

### Part V: Advanced Learning (Chapters 15-16)
- **Chapter 15**: Transfer Learning
- **Chapter 16**: Self-Supervised Learning

### Part VI: Applications (Chapters 17-19)
- **Chapter 17**: Computer Vision Applications
- **Chapter 18**: Natural Language Processing
- **Chapter 19**: Speech and Audio Processing

### Part VII: Reinforcement Learning (Chapters 20-21)
- **Chapter 20**: Reinforcement Learning Basics
- **Chapter 21**: Deep Reinforcement Learning (DQN, PPO)

### Part VIII: Specialized Topics (Chapters 22-25)
- **Chapter 22**: Graph Neural Networks
- **Chapter 23**: Efficient Deep Learning
- **Chapter 24**: Interpretability and Explainability
- **Chapter 25**: Advanced Topics and Future Directions

### Part IX: Language Models at Scale (Chapter 26)
- **Chapter 26**: Large Language Models (pretraining math, prompting, alignment objectives, serving, distillation, and modern-decoder accounting in **26-07**)

## 🚀 Getting Started

### Prerequisites
- Python programming
- Basic linear algebra (vectors, matrices)
- Calculus (derivatives, gradients)
- Probability and statistics

### Recommended Tools
- Python 3.7+
- NumPy
- Matplotlib
- Jupyter Notebook
- PyTorch or TensorFlow (for advanced topics)

### Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/deep-learning-course.git
cd deep-learning-course

# Install dependencies
pip install -r src/requirements.txt
```

## 📖 How to Use This Course

### Sequential Learning
Follow chapters in order for a complete learning experience:
1. Start with mathematical foundations (Chapter 00)
2. Build understanding of neural networks (Chapters 02-03)
3. Master core architectures (Chapters 04-08)
4. Learn training techniques (Chapters 09-10)
5. Explore generative models (Chapters 11-14)
6. Study applications (Chapters 17-19)
7. Treat LLMs as a dedicated track (Chapter 26) after Transformers and, optionally, after Ch.23 / Ch.20–21

### Topic-Specific Learning
Jump directly to topics of interest:
- Computer Vision → Chapters 04, 17
- Natural Language Processing → Chapters 05-08, 18, 26
- Large Language Models → Chapter 26 (architecture recap in 07–08; compression / KD recap in 23; modern-block accounting in 26-07)
- Generative AI → Chapters 11-14
- Reinforcement Learning → Chapters 20-21

### Interview practice (optional)
After the matching theory lesson, use the bilingual **01-98 Deep Learning Interviews practice track** and the chapter `*-98` companions (LLM-era original prompts live in **26-06**). Download the free PDF from [arXiv:2201.00650](https://arxiv.org/abs/2201.00650); this repository does not copy the book’s question bank.

### Reference Material
Use as a reference for:
- Algorithm implementations
- Mathematical formulas
- Architecture details
- Best practices

## 💡 What You'll Learn

By completing this course, you will:

1. ✅ Understand deep learning fundamentals and mathematics
2. ✅ Implement neural networks from scratch
3. ✅ Master CNN, RNN, LSTM, and Transformer architectures
4. ✅ Apply deep learning to computer vision and NLP
5. ✅ Build generative models (VAE, GANs)
6. ✅ Train models efficiently with modern techniques
7. ✅ Deploy models in production
8. ✅ Stay current with cutting-edge research

## 🛠️ Practical Implementations

Each chapter includes:
- **Clear explanations** of concepts
- **Mathematical derivations** with intuitions
- **Python code examples** using NumPy
- **Visualizations** of architectures and training
- **Best practices** and common pitfalls

### Example: Simple Neural Network
```python
import numpy as np

class NeuralNetwork:
    def __init__(self, layer_sizes):
        self.weights = []
        self.biases = []
        for i in range(1, len(layer_sizes)):
            w = np.random.randn(layer_sizes[i], layer_sizes[i-1]) * 0.01
            b = np.zeros((layer_sizes[i], 1))
            self.weights.append(w)
            self.biases.append(b)
    
    def forward(self, x):
        # Implementation details in course materials
        pass
```

## 📊 Course Highlights

### Comprehensive Coverage
- **200+ pages** of detailed content
- **50+ code examples** and implementations
- **100+ mathematical equations** explained
- **Dozens of diagrams** and visualizations

### Modern Topics
- Transformers and attention mechanisms
- Large language models (pretraining, prompting, alignment, distillation)
- Self-supervised learning
- Graph neural networks
- Model interpretability
- Efficient deep learning

### Real-World Focus
- Production deployment strategies
- Performance deep-learning
- Debugging techniques
- Best practices from industry

## 🤝 Contributing

Contributions are welcome! This course evolves with the field.

Ways to contribute:
- Report issues or typos
- Suggest improvements
- Add examples or explanations
- Propose new topics
- Share your implementations

## 📝 License

This course is released under the MIT License. See LICENSE.md for details.

## 🙏 Acknowledgments and References

### Recommended Books

This course is built upon these excellent deep learning resources:

1. **Deep Learning** by Ian Goodfellow, Yoshua Bengio, and Aaron Courville
   - The definitive textbook on deep learning
   - Comprehensive mathematical foundations
   - Available free online: [deeplearningbook.org](http://www.deeplearningbook.org/)

2. **Hands-On Machine Learning with Scikit-Learn, Keras, and TensorFlow** by Aurélien Géron
   - Practical, hands-on approach
   - Excellent for implementation
   - Covers end-to-end ML projects

3. **Understanding Deep Learning** by Simon J.D. Prince
   - Modern, accessible introduction
   - Clear explanations with intuitions
   - Excellent visual explanations

4. **MIT Deep Learning Book**
   - Comprehensive coverage of fundamentals
   - Strong theoretical foundations
   - From MIT's deep learning course

5. **Deep Learning Interviews** by Shlomo Kashani and Amir Ivry
   - Free solved interview / exam problems mapped onto this course as an optional practice track
   - Start at lesson **01-98 Deep Learning Interviews practice track** (English and Vietnamese)
   - PDF: [arXiv:2201.00650](https://arxiv.org/abs/2201.00650) — GitHub: [interviews.ai](https://github.com/BoltzmannEntropy/interviews.ai)
   - Download the book from arXiv; this repo does not reprint its question bank

### Course Inspirations

- Stanford CS231n (Convolutional Neural Networks for Visual Recognition)
- Stanford CS224n (Natural Language Processing with Deep Learning)
- MIT 6.S191 (Introduction to Deep Learning)
- Fast.ai Practical Deep Learning Course
- Research papers and cutting-edge tutorials

## 📧 Contact

For questions, suggestions, or discussions:
- Open an issue on GitHub
- Email: [your-email]
- Website: [your-website]

## 🎓 About

This comprehensive deep learning course was created to provide accessible, high-quality education in deep learning. Whether you're a student, researcher, or practitioner, this course offers a complete learning path from basics to advanced topics.

**Happy Learning! 🚀🧠**

---

**Star ⭐ this repo if you find it helpful!**
