# -*- coding: utf-8 -*-
"""
Created on Fri Jul 11 09:36:37 2025

@author: PC
"""

# -*- coding: utf-8 -*-
"""
Created on Wed Jun 29 15:20:07 2022

@author: 修齐治平
"""


import pandas as pd
import numpy as np
import networkx as nx
import scipy
import matplotlib.pyplot as plt
import random
import math


def inneig(juzhen,node):
    x=juzhen.index[juzhen[node]==1].tolist()
    return x

def CN(G,juzhen,node1,node2):
    return len(set(G.neighbors(node1)).intersection(set(inneig(juzhen, node2))))

def Salton(G,juzhen,node1,node2):
    if len(set(G.neighbors(node1)))*len(set(inneig(juzhen, node2)))==0:
        return 0
    else:
        x=len(set(G.neighbors(node1)).intersection(set(inneig(juzhen, node2))))
        y=math.sqrt(len(set(G.neighbors(node1)))*len(set(inneig(juzhen, node2))))
        return x/y

def jaccard(G,juzhen,node1,node2):
    if len(set(G.neighbors(node1)).union(set(inneig(juzhen, node2))))==0:
        return 0
    else:
        x=len(set(G.neighbors(node1)).intersection(set(inneig(juzhen, node2))))
        y=len(set(G.neighbors(node1)).union(set(inneig(juzhen, node2))))
        return  x/y

def srensen(G,juzhen,node1,node2):
    if len(set(G.neighbors(node1)))+len(set(inneig(juzhen, node2)))==0:
        return 0
    else:
        x=2*len(set(G.neighbors(node1)).intersection(set(inneig(juzhen, node2))))
        y=len(set(G.neighbors(node1)))+len(set(inneig(juzhen, node2)))
        return x/y


def hpi(G,juzhen,node1,node2):
    if min(len(set(G.neighbors(node1))),len(set(inneig(juzhen, node2))))==0:
        return 0
    else:
        x=len(set(G.neighbors(node1)).intersection(set(inneig(juzhen, node2))))
        y=min(len(set(G.neighbors(node1))),len(set(inneig(juzhen, node2))))
        return x/y

def hdi(G,juzhen,node1,node2):
    if max(len(set(G.neighbors(node1))),len(set(inneig(juzhen, node2))))==0:
        return 0
    else:     
        x=len(set(G.neighbors(node1)).intersection(set(inneig(juzhen, node2))))
        y=max(len(set(G.neighbors(node1))),len(set(inneig(juzhen, node2))))
        return x/y

def lhni(G,juzhen,node1,node2):
    if len(set(G.neighbors(node1)))*len(set(inneig(juzhen, node2)))==0:
        return 0
    else:
        x=len(set(G.neighbors(node1)).intersection(set(inneig(juzhen, node2))))
        y=len(set(G.neighbors(node1)))*len(set(inneig(juzhen, node2)))
        return x/y

def AA(G,juzhen,node1,node2):
    x=0
    if len(set(G.neighbors(node1)).intersection(set(inneig(juzhen, node2))))==0:
        x=0
    else:
        for z in set(G.neighbors(node1)).intersection(set(inneig(juzhen, node2))):
            x=x+1/(math.log(len(set(G.neighbors(z))))+1)
    return x

def RA(G,juzhen,node1,node2):
    x=0
    if len(set(G.neighbors(node1)).intersection(set(inneig(juzhen, node2))))==0:
        x=0
    else:
        for z in set(G.neighbors(node1)).intersection(set(inneig(juzhen, node2))):
            x=x+1/(len(set(G.neighbors(z))))
    return x

def PA(G,juzhen,node1,node2):
    return len(set(G.neighbors(node1)))*len(set(inneig(juzhen, node2)))

def CC(G,juzhen,node1,node2):
    return len(set(G.neighbors(node1)).intersection(set(G.neighbors(node2))))

def BC(G,juzhen,node1,node2):
    return len(set(inneig(juzhen, node1)).intersection(set(inneig(juzhen, node2))))

x=pd.read_csv('网1真矫正后.csv')
X=pd.read_csv('节点1矫正后大二132.csv')
node=[k for k in X.iloc[:,0].values]#获取节点
edgs=[tuple(i)for i in x.values]#以元组获取边列表
(1,3)not in edgs#用此方法判断

kongbian=[]
for i in X['id']:
    for j in X['id']:
        if i==j:
            continue
       # else:
        elif (i,j) not in edgs:
            kongbian.append((i,j))

G=nx.DiGraph()
G.add_nodes_from(node)
G.add_edges_from(edgs)
juzhen=nx.to_pandas_adjacency(G,node)
juzhen=nx.to_numpy_matrix(G)
juzhen=pd.DataFrame(juzhen)
juzhen.index=X['id']
juzhen.columns=X['id']

shili=juzhen.index[juzhen[1]==1].tolist()#列表获取节点入度
list(G.neighbors(125))#出度
jiedian6=inneig(juzhen, 125)#根据前面写的获得入度的函数
set(G.neighbors(1))
set(inneig(juzhen,1))

juzhen[2]==1
juzhen[1]==1



random.seed(1)
testedgs=random.sample(edgs,64)

for i in testedgs:
    edgs.remove(i)
G1=nx.DiGraph()
G1.add_nodes_from(node)
G1.add_edges_from(edgs)    
juzhen1=nx.to_numpy_matrix(G1)
juzhen1=pd.DataFrame(juzhen1)
juzhen1.index=X['id']
juzhen1.columns=X['id']

methods=[CN,jaccard,srensen]
methods_name=['CN','jaccard','srensen']

yuce_list=[16,39,45,74,33,120,122,28]

for method in methods:
    for a in yuce_list:
        new_node=[k for k in X.iloc[:,0].values]
        new_node.remove(a)
        zjdefen={}
        for i in new_node:
            zjdefen[i]=method(G,juzhen,a,i)
        fangfa=pd.DataFrame.from_dict(zjdefen,orient='index')
        fangfa.to_csv('srensen.csv')
        

      

methods = [CN, jaccard, srensen,Salton,hpi]  # 假设这些是计算分数的函数
methods_name = ['CN', 'jaccard', 'srensen','Salton','hpi']
yuce_list = [122]

for method_idx, method in enumerate(methods):
    method_name = methods_name[method_idx]
    for a in yuce_list:
        new_node = [k for k in X.iloc[:,0].values]
        new_node.remove(a)
        zjdefen = {}
        for i in new_node:
            zjdefen[i] = method(G, juzhen, a, i)
        # 使用方法名和预测值作为唯一文件名
        filename = f'{method_name}_{a}.csv'
        fangfa = pd.DataFrame.from_dict(zjdefen, orient='index')
        fangfa.to_csv(filename)

set(G.neighbors(90)).intersection(set(G.neighbors(122)))
inneig(juzhen,98)
#######################################################################
#######################################################################
methods=[CN,Salton,jaccard,srensen,hpi,hdi,lhni,AA,RA,PA]
methods_name=['CN','Salton','jaccard','srensen','hpi','hdi','lhni','AA','RA','PA']
name_count=0
for method in methods:
    auc=0
    rs=0
    prec=0
    for i in range(100):  
        edgs=[tuple(i)for i in x.values]#循环开始前
        random.seed(i)
        testedgs=random.sample(edgs,27)
        
        for i in testedgs:
            edgs.remove(i)
        G1=nx.DiGraph()
        G1.add_nodes_from(node)
        G1.add_edges_from(edgs)    
        juzhen1=nx.to_numpy_matrix(G1)
        juzhen1=pd.DataFrame(juzhen1)
        juzhen1.index=X['id']
        juzhen1.columns=X['id']
        
        defen=0
        for i in range(10000):
            zhen=random.choice(testedgs)
            zhendefen=method(G1,juzhen1,zhen[0],zhen[1])
            jia=random.choice(kongbian)
            jiadefen=method(G1,juzhen1,jia[0],jia[1])
            if zhendefen>jiadefen:
                defen=defen+1
            elif zhendefen==jiadefen:
                defen=defen+0.5
            
        auc_=defen/10000
        auc=auc+auc_
        
        newtest=testedgs+kongbian
        zidian={}
        for i in newtest:
            defen_pc=method(G1,juzhen1,i[0],i[1])
            zidian[i]=defen_pc
        d_order=sorted(zidian.items(),key=lambda x:x[1],reverse=True) #降序排名
        
        rs_=0
        for i in testedgs:
            defen_rs=(d_order.index((i,method(G1,juzhen1,i[0],i[1])))+1)/12861
            rs_=rs_+defen_rs
        rs_=rs_/27    
        rs=rs+rs_
        
        
        newfen=0
        for i in range(27):
            if d_order[i][0] in testedgs:
                newfen=newfen+1
        prec_=newfen/27
        prec=prec+prec_
        
    auc=auc/100
    rs=rs/100
    prec=prec/100
    name_count=name_count+1
    print("the auc of %s is %s"%(methods_name[name_count-1],auc))
    print("the rs of %s is %s"%(methods_name[name_count-1],rs))
    print("the prec of %s is %s"%(methods_name[name_count-1],prec))