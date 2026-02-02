# Pscan代码详解
在学习Mamba的Selective_scan算法的时候，我遇到了很多困难，不理解是怎么实现的扫描算法，这是Mamba的核心，是它能实现高效率的训练的基础。

在网上查找资料后，找到了一份开源的Mamba模型在Pytorch上的改进和应用。这份资料在pytorch上直接实现了Mamba的并行扫描，不需要CUDA，在性能上只是略微落后于原文使用CUDA实现的版本，这个repo的主要目标是让人们学习和理解Mamba的原理，而不是用它来完成实际的工作。现在它的接口已经开源在transformers库中。
本文只介绍repo中的pscan的实现，解释原理和算法还有数据处理的细节，让读者易于理解。pscan用二叉树的方式，在原理上实现了Mamba原论文使用CUDA进行加速的scan算法。但是资料中给出了代码，和一部分未完成的教程———只介绍了前缀求和算法，这也是我写这篇教程的动机。所以我在本文中先介绍前缀求和算法，然后
再详细介绍资料中的pscan.py中的代码，讲清楚代码中是如何处理数据、实现并行扫描的scan算法。本文不介绍Mamba的基础内容，假定读者已经了解Mamba模型，只介绍了scan算法的具体原理。原资料来自：
```aiignore
https://github.com/alxndrTL/mamba.py/tree/main
```
## 前缀求和算法

先介绍一种时间复杂度为O(2logn)，空间复杂度为O(n)的原地前缀求和算法，n为序列长度。主要思想是通过二叉树，将for-loop控制在logn次，同时pytorch中对数据的加法乘法可以并行操作。

接下来以序列[1,2,3,4,5,6,7,8]为例子。
序列的长度一般为2的幂次，不足的应该在末尾补0。
算法一共有两步，分别是up-sweep\down-sweep每一步的时间复杂度都是O(logn)。

- **Up-sweep**
  每次将序列L中的数据两两结合，成为一个数据对，并将加和结果更新到数据对的第二位。经过log(n)次即可完成Up-sweep。
  ![image.png](/assets/1.png)
  如图共三次处理，得到了前八个数的前缀和。
  但是我们希望得到每一个数的前缀和，应该怎么办？其实可以利用up-sweep每一步的计算结果来求解。
  ![image.png](/assets/2.png)
  如果观察操作过程，可以发现不同的操作阶段，某些位置上存放的数的意义发生了改变。比如第4个位置在操作结束后存放着1->4的加和，第8个位置存放了1->8的前缀和，第6个位置存放了5->6的前缀和。
  
  当前up-sweep后序列的结果为[1,3,3,10,5,11,7,36]
  
  因此我们可以通过一些操作，将一些还不是存放着前缀和的位置，加上它缺少的东西。比如说位置i需要存放前i个数的和，对于i=5，我们需要它存放前五个数的前缀和，而目前它只存放了它自己。
- **Down-sweep**
  在down-sweep中，我们以最后一个位置为根，经过log(n)次操作，生成一颗二叉树。
  如果在图中去理解down-sweep所做的事情，就是对于一个左节点A，如果A的父节点B是一个右节点，就把B的左兄弟C的值加到A身上。
  ![image.png](/assets/3)

  - 观察图中，对于位置i=3 5 6 7都是这样的节点。实际上，从3开始，凡是不为2的幂次的位置，都会需要这样的操作，根本原因是在up-sweep阶段两两结合时，加和结果的存放位置是二元组的第二个位置，这些位置在刚好是2的幂次的同时还保存了前缀和的结果。

  - 从图上来看，可能会有人有些疑问，当处理第五个节点时，只是把3->4加到位置5上，变成了3->5，不能形成前缀和。实际上，我们做的是原地操作，位置四在up-sweep完成时已经变成了1->4，因此这样做没问题。在图上直观来看很容易，但是用代码实现却比较棘手。
  
  - num_steps = $log_2(n)$ 为需要操作的次数
  - k = num_steps-1 每次递减1,到-1停止。之所以让k = numsteps-1是为了后续for-loop方便操作。

  - 1. 在序列中从位置 $2^{k}-1$开始，到位置$L$结束，每$2^k$个数取一个
    2. 将取到的数两两分组，**除了第一组**外，将$t-1$组的第二个数加到$t$组的第一个数上。(核心操作)。
    3. 如此循环

  根据给出的例子实际走一遍循环：
  将会看到，在
  1    3    3    10    5    11    7    36 中，
  先取$k = 2$，从$2^k-1=3$号位置开始，每$2^k=4$个取一个数，数组下标从0开始，因此取得:
  $X[3] = 10 X[7] = 36$
  **只有一组数对因此跳过后续操作**；

  $K=1$，从1开始每2个数取一个
  得到:
  $X[1]=3 X[3]=10 X[5]=11 X[7]=36$
  错位相加得到:
  $X[1]=3 X[3]=10 X[5]=21 X[7]=36$

  $K=0$，从0开始每一个取一个数
  **1    3    3    10    5    21    7    36**
  错位相加
  **1    3    6    10   15   21    28    36**
  这正是1-8的前缀和。
  通过这样的方式，down-sweep完成后就将原序列在$O(log_2(n))$的时间内原地变成了一个前缀和序列。

**前缀积的计算方式和前缀和没有区别，只不过加法变为乘法。**

## pscan的实际处理

### 填充函数
由于算法只能处理序列长度为2的幂次方的数据，因此对输入的数据都要进行检查和填充。
```
def npo2(len):
    """
    Returns the next power of 2 above len
    返回大于等于序列长度的最小的2的幂次数
    """

    return 2 ** math.ceil(math.log2(len))
```
```
def pad_npo2(X):
    """
    Pads input length dim to the next power of 2

    Args:
        X : (B, L, D, N)

    Returns:
        Y : (B, npo2(L), D, N)
    """

    len_npo2 = npo2(X.size(1))
    pad_tuple = (0, 0, 0, 0, 0, len_npo2 - X.size(1))
    #每两个参数代表一个维度，1 2代表倒数第一维度 第六个位置的参数代表在数据的
    #倒数第三维度的右侧补充len_npo2 - X.size(1)个数 
    return F.pad(X, pad_tuple, "constant", 0)
```
### Pscan函数
```
@staticmethod
def pscan(A, X):
  # A : (B, D, L, N)
  # X : (B, D, L, N)

  # modifies X in place by doing a parallel scan.
  # more formally, X will be populated by these values :
  # H[t] = A[t] * H[t-1] + X[t] with H[0] = 0
  # which are computed in parallel (2*log2(T) sequential steps (ideally), instead of T sequential steps)

  # only supports L that is a power of two (mainly for a clearer code)
  
  B, D, L, _ = A.size()
  num_steps = int(math.log2(L))

  # up sweep (last 2 steps unfolded)
  Aa = A
  Xa = X
  for _ in range(num_steps-2):
      T = Xa.size(2)
      Aa = Aa.view(B, D, T//2, 2, -1)
      Xa = Xa.view(B, D, T//2, 2, -1)
      
      Xa[:, :, :, 1].add_(Aa[:, :, :, 1].mul(Xa[:, :, :, 0]))
      Aa[:, :, :, 1].mul_(Aa[:, :, :, 0])

      Aa = Aa[:, :, :, 1]
      Xa = Xa[:, :, :, 1]

  # we have only 4, 2 or 1 nodes left
  if Xa.size(2) == 4:
      Xa[:, :, 1].add_(Aa[:, :, 1].mul(Xa[:, :, 0]))
      Aa[:, :, 1].mul_(Aa[:, :, 0])
      # 这样做没错的，我看错了括号的位置，导致我以为Aa[:, :, 2].mul(Xa[:, :, 1]还需要乘个Aa[:, :, 3]
      Xa[:, :, 3].add_(Aa[:, :, 3].mul(Xa[:, :, 2] + Aa[:, :, 2].mul(Xa[:, :, 1])))
  elif Xa.size(2) == 2:
      Xa[:, :, 1].add_(Aa[:, :, 1].mul(Xa[:, :, 0]))
      return
  else:
      return

  # down sweep (first 2 steps unfolded)
  Aa = A[:, :, 2**(num_steps-2)-1:L:2**(num_steps-2)]
  Xa = X[:, :, 2**(num_steps-2)-1:L:2**(num_steps-2)]
  Xa[:, :, 2].add_(Aa[:, :, 2].mul(Xa[:, :, 1]))
  Aa[:, :, 2].mul_(Aa[:, :, 1])

  for k in range(num_steps-3, -1, -1):
      Aa = A[:, :, 2**k-1:L:2**k]
      Xa = X[:, :, 2**k-1:L:2**k]

      T = Xa.size(2)
      Aa = Aa.view(B, D, T//2, 2, -1)
      Xa = Xa.view(B, D, T//2, 2, -1)

      Xa[:, :, 1:, 0].add_(Aa[:, :, 1:, 0].mul(Xa[:, :, :-1, 1]))
      Aa[:, :, 1:, 0].mul_(Aa[:, :, :-1, 1])
```
该函数接受A和X，都是来自于selective的与输入有关的数据，维度为(B,L,D,N)
分别代表Batch_size，序列长度，每个时间步的维度，其它维度信息。
最终将A变成了前缀积的形式，X变成了H[t] = A[t] * H[t-1] + X[t] with H[0] = 0的形式。

我们只介绍down-sweep的细节和重点。up-sweep的过程相对容易理解，所以不过多介绍了。

下面这一段就是前面介绍的错位相加、相乘的实际做法：
作者将最初的两步单独拿出来处理，最初的两步down-sweep会在序列中取得四个数
以L=16为例子，最开始会从下标3开始到末尾结束，每四个数取一个。从数学的角度来理解就是$2^n / 2^{n-2} = 4$ 个数
```
# down sweep (first 2 steps unfolded)
Aa = A[:, :, 2**(num_steps-2)-1:L:2**(num_steps-2)]
Xa = X[:, :, 2**(num_steps-2)-1:L:2**(num_steps-2)]
Xa[:, :, 2].add_(Aa[:, :, 2].mul(Xa[:, :, 1]))
Aa[:, :, 2].mul_(Aa[:, :, 1])
```
为什么要这么设计呢？
之前的down-sweep算法中提到过，若仅仅有一组元素对，则不需要任何处理。如果不提前单独处理最开始的四个元素，而是把它们放到for-loop中处理，会导致第一次循环时只取两个位置，形成一对元素对，是不应该做任何处理的。为了代码不出错，需要在for-loop中加一个判断条件来查看是否是第一次取得位置，一方面代码不好看，一方面影响效率。

那为什么偏偏是单独处理最开始的四个元素，而不是八个元素或者两个元素？
因为只处理最开始的两个元素没有意义，只有取得四个元素位置的时候，才会出现之前down-sweep算法中未形成前缀和(在这里是积)的位置，然后进行错位相加(相乘)。
而最开始处理八个元素没有什么必要，在for-loop中处理即可。

然后再计算：

```
for k in range(num_steps-3, -1, -1):
  Aa = A[:, :, 2**k-1:L:2**k]
  Xa = X[:, :, 2**k-1:L:2**k]

  T = Xa.size(2)
  Aa = Aa.view(B, D, T//2, 2, -1)
  Xa = Xa.view(B, D, T//2, 2, -1)

  Xa[:, :, 1:, 0].add_(Aa[:, :, 1:, 0].mul(Xa[:, :, :-1, 1]))
  Aa[:, :, 1:, 0].mul_(Aa[:, :, :-1, 1])
```
首先计算将Xa Aa的L维度进行切割 划分为二元组。
对于Xa，首先将Aa划分的数据对的第1位数据，从第2个数据对到最后一个数据对，与Xa划分的所有数据对的第2位数据，从第1个数据对到倒数第二个，相乘，也就是错位相乘，然后将结果加到Aa对应位置的Xa上。形象的来说，就是：
![alt text](/assets/4.png)

然后对于Aa，对所有数据对从第二个开始，每个数据对的第1个位置，乘以它上一个数据对的第2个位置。
![alt text](/assets/5.png)

这样就实现了错位相乘等操作，得出前缀积和加权前缀积的处理。（原理已经在最开始讲过）

### Pscan_rev函数
这个函数是Pscan函数的镜像操作，Pscan最终从左至右，按照序列的顺序系形成了前缀积，Pscan_rev函数通过完全镜像的操作，使得按照和序列相反的顺序，从右至左地生成了一系列前缀积，用于Backward的操作。细节在后续介绍Backword时，详细说明。

### Forward函数
```
@staticmethod
def forward(ctx, A_in, X_in):
    """
    Applies the parallel scan operation, as defined above. Returns a new tensor.
    If you can, privilege sequence lengths that are powers of two.

    Args:
        A_in : (B, L, D, N)
        X_in : (B, L, D, N)

    Returns:
        H : (B, L, D, N)
    """

    L = X_in.size(1)

    # cloning is requiered because of the in-place ops
    if L == npo2(L):
        A = A_in.clone()
        X = X_in.clone()
    else:
        # pad tensors (and clone btw)
        A = pad_npo2(A_in) # (B, npo2(L), D, N)
        X = pad_npo2(X_in) # (B, npo2(L), D, N)
    
    # prepare tensors
    A = A.transpose(2, 1) # (B, D, npo2(L), N)
    X = X.transpose(2, 1) # (B, D, npo2(L), N)

    # parallel scan (modifies X in-place)
    PScan.pscan(A, X)

    ctx.save_for_backward(A_in, X)
    
    # slice [:, :L] (cut if there was padding)
    return X.transpose(2, 1)[:, :L]
```
Forward函数接收A_in X_in等输入，来自selective的输入。返回一组递推出的隐藏状态H。他们的形状都是(B,D,L,N).

对于X_in A_in,由于我们的Pscan算法是原地操作，会改变传入变量的值，因此必须把X_in, A_in克隆一份，防止修改原始输入，这些原始输入后面要用来Backword时计算损失。

首先是Padding和transpose操作，获得形状合适的A和X后，进行pscan操作，X就变成了一组等价于递推后的隐藏状态。然后将Xtranspose回原来的形状，剪裁掉padding多出来的数据，然后返回结果。

### Backward
```
@staticmethod
def backward(ctx, grad_output_in):
  """
  Flows the gradient from the output to the input. Returns two new tensors.

  Args:
      ctx : A_in : (B, L, D, N), X : (B, D, L, N)
      grad_output_in : (B, L, D, N)

  Returns:
      gradA : (B, L, D, N), gradX : (B, L, D, N)
  """

  A_in, X = ctx.saved_tensors
  # X时hidden state，A是原本的A
  L = grad_output_in.size(1)
  # grad_output_in是forward结束后的结果、输出
  # cloning is requiered because of the in-place ops
  if L == npo2(L):
      grad_output = grad_output_in.clone()
      # the next padding will clone A_in
  else:
      grad_output = pad_npo2(grad_output_in) # (B, npo2(L), D, N)
      A_in = pad_npo2(A_in) # (B, npo2(L), D, N)

  # prepare tensors
  grad_output = grad_output.transpose(2, 1)
  A_in = A_in.transpose(2, 1) # (B, D, npo2(L), N)
  A = torch.nn.functional.pad(A_in[:, :, 1:], (0, 0, 0, 1)) # (B, D, npo2(L), N) shift 1 to the left (see hand derivation)
  # 对A的L维度去掉第一个，在末尾添上0。因为 g1全=g1+a2*g2全，为了对齐位置，要对grad_output计算前缀积形成的和。若t从1开始，最多项的前缀积是从a2乘到al


  # reverse parallel scan (modifies grad_output in-place)
  PScan.pscan_rev(A, grad_output)
  # 反向计算前缀积

  Q = torch.zeros_like(X)
  Q[:, :, 1:].add_(X[:, :, :-1] * grad_output[:, :, 1:])
  # X的梯度就是gradX = grad_output.transpose(2, 1)[:, :L]
  # A的梯度是hidden_state与grad_output的乘积，错位相乘
  # h_t=a_t * h_{t-1} + x_t
  # 梯度求出来就是 g_t全 * h_{t-1}
  # 这里g_t全是pscan_rev过的grad_output, h_{t-1}是隐藏状态，为X，因此X取第一个到倒数第二个，grad_output取第二个到最后一个即可。
  return Q.transpose(2, 1)[:, :L], grad_output.transpose(2, 1)[:, :L]
```
Backward中有很多值得注意的细节，也有一些数学上的推导，接下来详细讲讲。
```
ctx.save_for_backward(A_in, X)
```
在上一步Forward中，我们保存了原始的A_in输入和pscan递推后的X专门给Bacnward使用，此处的X已经不是原始输入了，而是一组隐藏状态$H={h_1, h_2, ..., h_L}$,这是pscan后的结果。

grad_output_in是pytorch自动生成的根据模型给出的概率分布和真实值的均方误差计算好的梯度。即损失函数$L$对Forward输出的H生成的独立梯度，不是最终的完整的梯度。

这样我们就清楚了各个重要参数，grad_output_in、A_in、X的含义。

我们知道，反向传播需要计算损失函数对模型输入$X_{in}$, $A_{in}$的梯度，从而了解到如何调整模型参数才能够使得损失最小化。我们先看Forward的数学模型：
$h_t = a_t * h_{t-1} + x_t$
在这里我们让$h_0 = 0$，意思是初始状态设为0。

因为$L$可以直接针对Forward输出结果$h_t$进行求导(pytroch自动完成)，这里的求导结果不是最终结果，仅仅是pytorch通过损失函数和forward的输出结果计算出的独立梯度。从Forward中可以看出，$h_t$首先会直接影响$L$，它还可以通过影响$h_{t+1}$、$h_{t+2}$...间接影响$L$，所以真正的梯度$h_t$应该是：
![alt text](/assets/6.png)

![alt text](/assets/image-1.png)

将$a_{t+1}$提出后得到：
![alt text](/assets/image-2.png)

所以我们就推导出了完整的的$g_t$，后续的$g_t$都默认为完整的$g_t$，而**不是**pytorch自动计算得出的grad_output_in独立梯度。

 而$x_t$、$a_t$都出现在$h_t$的推导公式中，根据链式求导规则，就能得出$L$对$x_t$、$a_t$的偏导数：
 ![alt text](/assets/image-3.png)

到目前为止，我们推导出来了$L$对$g_t$、$x_t$、$a_t$的偏导数，根绝这些公式，我们就可以计算Scan网络中的真正的梯度了。接下来看代码是如何处理的。

- 首先取得数据，克隆、填充、然后变换维度，为了后续的梯度计算做准备。
    ```

    A_in, X = ctx.saved_tensors
    # X时hidden state，A是原本的A
    L = grad_output_in.size(1)
    # grad_output_in是forward结束后的结果、输出
    # cloning is requiered because of the in-place ops
    if L == npo2(L):
        grad_output = grad_output_in.clone()
        # the next padding will clone A_in
    else:
        grad_output = pad_npo2(grad_output_in) # (B, npo2(L), D, N)
        A_in = pad_npo2(A_in) # (B, npo2(L), D, N)

    # prepare tensors
    grad_output = grad_output.transpose(2, 1)
    A_in = A_in.transpose(2, 1) # (B, D, npo2(L), N)
    A = torch.nn.functional.pad(A_in[:, :, 1:], (0, 0, 0, 1)) # (B, D, npo2(L), N) shift 1 to the left (see hand derivation)
    # 对A的L维度去掉第一个，在末尾添上0。因为 g1全=g1+a2*g2全，为了对齐位置，要对grad_output计算前缀积形成的和。若t从1开始，最多项的前缀积是从a2乘到al
    ```
    这里有一处细节
    ```
    A = torch.nn.functional.pad(A_in[:, :, 1:], (0, 0, 0, 1)) # (B, D, npo2(L), N) shift 1 to the left (see hand derivation)
    ```
    这行代码把A向左移动了一位，丢弃了A[0],并在末尾补0。因为计算真实梯度的时候，用的是反向Pscan算法原地计算前缀积$g[0]=g[0] + a[1] * g[1]$为了对齐位置这么做。
- 反向计算前缀积
    ```
    # reverse parallel scan (modifies grad_output in-place)
    PScan.pscan_rev(A, grad_output)
    # 反向计算前缀积
    ```
    pscan_rev是pscan的反向操作，把A和grad_output进行从后向前的维护前缀积和加权前缀积，也就是说，根据之前推导的$g_t$的公式，可以直观的看出来这是pscan的镜像操作：
    ![alt text](/assets/image-4.png)
    这样就得到了真实的$g_t$梯度。

- 计算$A_t$、$X_t$的梯度
    ```
    Q = torch.zeros_like(X)
    Q[:, :, 1:].add_(X[:, :, :-1] * grad_output[:, :, 1:])
    # X的梯度就是gradX = grad_output.transpose(2, 1)[:, :L]
    # A的梯度是hidden_state与grad_output的乘积，错位相乘
    # h_t=a_t * h_{t-1} + x_t
    # 梯度求出来就是 g_t全 * h_{t-1}
    # 这里g_t全是pscan_rev过的grad_output, h_{t-1}是隐藏状态，为X，因此X取第一个到倒数第二个，grad_output取第二个到最后一个即可。
    ```
    Q用来存储$A_t$的梯度，根据$A_t$梯度的公式：$g_t * h_{t-1}$,将hidden_state和X错位相乘，存入Q中。
    $X_t$的梯度根据公式就是$g_t$。
- 返回结果
    ```
    return Q.transpose(2, 1)[:, :L], grad_output.transpose(2, 1)[:, :L]
    ```
    分别返回$A_t$、$X_t$的梯度，注意要变换回原来的维度(B,L,D,N)，同时裁去多余的数据。




























