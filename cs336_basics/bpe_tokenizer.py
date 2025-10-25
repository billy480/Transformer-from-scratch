
# test = 'hello! 你好吗'
# utf8_encoded = test.encode('utf-32')
# print(type(utf8_encoded))

# list(utf8_encoded)
# print(len(test))
# print(len(utf8_encoded))
# # print(utf8_encoded.decode('utf-16'))

# def decode_utf8(bytestring:bytes):
#     return "".join([bytes([b]).decode('utf-8') for b in bytestring])

# print('你好'.encode('utf-8'))
# print('\xe4\xbd'.decode('utf-8'))

import regex as re
from collections import defaultdict
from pretokenization_example import find_chunk_boundaries
from multiprocessing import Pool
# PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
# print(re.findall(PAT,"some text that i'll pre-tokenize "))

# GPT-2 风格 pretokenizer pattern （和作业一致）
PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


from collections import defaultdict
import regex as re

def process_chunk(args):
    path, start, end, special_tokens, PAT = args
    local_word_freq = defaultdict(int)
    pat_re = re.compile(PAT)
    
    with open(path, "rb") as f:
        f.seek(start)
        chunk = f.read(end - start).decode("utf-8", errors="ignore")
    
    split_pattern = "(" + "|".join(re.escape(s) for s in special_tokens) + ")"
    parts = re.split(split_pattern, chunk)
    # 注意：chunk 是一个字符串，不需要再遍历每个字符
    # 而是直接对整个 chunk 做正则匹配
    for part in parts:
        if part in special_tokens:
            continue
        for m in pat_re.finditer(part):
            token_str = m.group(0)
            if token_str in special_tokens:
                continue
            token_bytes = token_str.encode("utf-8")
            token_tuple = tuple(bytes([b]) for b in token_bytes)
            local_word_freq[token_tuple] += 1
    
    return local_word_freq


def train_bpe(input_path, vocab_size, special_tokens):
    '''
        Input:
        input_path:str
        vocab_size:int
        special_tokens:list[str]

        Returns:
        vocab:dict[int,bytes]
        merges: list[tuple[bytes, bytes]]
    '''
    # initialize vocabulary
    vocab={}
    for i in range(len(special_tokens)):
        vocab[i]=special_tokens[i].encode('utf-8')

    initial_len = len(vocab)
    for i in range(256):
        index = initial_len + i
        vocab[index] = bytes([index-1])

    # # chunking file
    # with open(input_path,'r',encoding = 'utf-8') as file:
    #     contents = file.read()

    # if special_tokens:
    #     split_PAT = "(" + "|".join(re.escape(s) for s in special_tokens) + ")"
    #     chunks = re.split(split_PAT, contents)
    # else:
    #     chunks = [contents]

        ## Usage
    with open(input_path, "rb") as f:
        num_processes = 20
        boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")

    # 构造参数列表
    tasks = [(input_path, start, end, special_tokens, PAT)
            for start, end in zip(boundaries[:-1], boundaries[1:])]

    # 并行执行 pre-tokenization
    with Pool(num_processes) as pool:
        results = pool.map(process_chunk, tasks)

    # 合并结果
    word_freq = defaultdict(int)
    for partial in results:
        for k, v in partial.items():
            word_freq[k] += v

    merges: List[Tuple[bytes, bytes]] = []


    # initialize pair frequency
    pair_freq = defaultdict(int)
    for word in word_freq:
        if len(word)<2:
            continue
        for i in range(len(word)-1):
            pair = (word[i],word[i+1])
            pair_freq[pair]+=word_freq[word]

    # start merging
    while len(vocab) < vocab_size:
        add_dict = defaultdict(int)
        reduce_dict = defaultdict(int)
        # accumulate and rank pairs    
        # rank of pair frequency
        if not pair_freq:
            break
        best_key = None
        best_freq = 0
        for key in pair_freq:
            if best_key == None:
                best_key = key
            if pair_freq[key]>best_freq:
                best_key = key
                best_freq = pair_freq[key]
            elif pair_freq[key] == best_freq:
                if key[0] > best_key[0]:
                    best_key = key
                elif key[0] == best_key[0] and key[1] > best_key[1]:
                    best_key = key
                    
        if best_freq == 0:
            break
        # choose best to merges
        a,b = best_key
        merged = a + b
        merges.append(best_key)

        vocab[len(vocab)]=merged
        word_freq_new = defaultdict(int)
        for token_seq, count in word_freq.items():
            i = 0
            new_seq = []
            while i < len(token_seq):
                if i < len(token_seq)-1 and token_seq[i] == a and token_seq[i+1] == b:
                    new_seq.append(merged)
                    # update pair frequency to new/ sub-new pair
                    if i > 0:
                        old_pair = (token_seq[i-1],a)
                        new_pair = (token_seq[i-1],merged)
                        add_dict[new_pair] += count
                        reduce_dict[old_pair] -= count
                    if i < len(token_seq)-2:
                        old_pair = (b, token_seq[i+2])
                        new_pair = (merged,token_seq[i+2])
                        add_dict[new_pair] += count
                        reduce_dict[old_pair] -= count
                    i+=2
                else:
                    new_seq.append(token_seq[i])
                    i+=1
            word_freq_new[tuple(new_seq)]+=count
        word_freq = word_freq_new
        # update pair frequency
        for item, count in add_dict.items():
            pair_freq[item]+=count
        for item, count in reduce_dict.items():
            pair_freq[item]+=count
        pair_freq[(a,b)]=0
        # break
    # print(vocab)

    return vocab, merges

if __name__ == "__main__":
    vocab, merges = train_bpe('/home/xbl/cs336/assignment1-basics/data/TinyStoriesV2-GPT4-train.txt', 1000, ['<|endoftext|>'])

