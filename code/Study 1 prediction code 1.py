# -*- coding: utf-8 -*-
"""
Created on Tue Jun 21 12:07:46 2022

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

x=pd.read_csv('网络一边 真.csv')
X=pd.read_csv('节点列表 一真.csv')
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
juzhen=nx.to_numpy_matrix(G)
juzhen=pd.DataFrame(juzhen)
juzhen.index=X['id']
juzhen.columns=X['id']

shili=juzhen.index[juzhen[1]==1].tolist()#列表获取节点入度
list(G.neighbors(125))#出度
jiedian6=inneig(juzhen, 125)
set(G.neighbors(1))
set(inneig(juzhen,1))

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
            defen_rs=(d_order.index((i,method(G1,juzhen1,i[0],i[1])))+1)/12535
            rs_=rs_+defen_rs
        rs_=rs_/64    
        rs=rs+rs_
        
        
        newfen=0
        for i in range(64):
            if d_order[i][0] in testedgs:
                newfen=newfen+1
        prec_=newfen/64
        prec=prec+prec_
        
    auc=auc/100
    rs=rs/100
    prec=prec/100
    name_count=name_count+1
    print("the auc of %s is %s"%(methods_name[name_count-1],auc))
    print("the rs of %s is %s"%(methods_name[name_count-1],rs))
    print("the prec of %s is %s"%(methods_name[name_count-1],prec))


#######################################################################
#######################################################################
##########------三个评价方式
##########------auc rs prec

##########------method1 CN

defen=0
testedgs[0][1]
for i in range(10000):
    zhen=random.choice(testedgs)
    zhendefen=CN(G1,juzhen1,zhen[0],zhen[1])
    jia=random.choice(kongbian)
    jiadefen=CN(G1,juzhen1,jia[0],jia[1])
    if zhendefen>jiadefen:
        defen=defen+1
    elif zhendefen==jiadefen:
        defen=defen+0.5
        
auc=defen/10000


newtest=testedgs+kongbian
zidian={}
for i in newtest:
    defen_pc=CN(G1,juzhen1,i[0],i[1])
    zidian[i]=defen_pc
d_order=sorted(zidian.items(),key=lambda x:x[1],reverse=True) 

rs=0
for i in testedgs:
    defen_rs=(d_order.index((i,CN(G1,juzhen1,i[0],i[1])))+1)/12535
    rs=rs+defen_rs
rs=rs/64    
    
d_order[18][0] in testedgs
newfen=0
for i in range(64):
    if d_order[i][0] in testedgs:
        newfen=newfen+1
prec=newfen/64
        
        

##########------method2 Salton

'''Salton(G1, juzhen1, 1, 3)#测试
defen2=0
for i in range(10000):
    zhen2=random.choice(testedgs)
    zhendefen2=Salton(G1,juzhen1,zhen2[0],zhen2[1])
    jia2=random.choice(kongbian)
    jiadefen2=Salton(G1,juzhen1,jia2[0],jia2[1])
    if zhendefen2>jiadefen2:
        defen2=defen2+1
    elif zhendefen2==jiadefen2:
        defen2=defen2+0.5
auc2=defen2/10000'''

##########------method3 jaccard

jaccard(G1, juzhen1, 1, 5)
defen3=0
for i in range(10000):
    zhen3=random.choice(testedgs)
    zhendefen3=jaccard(G1,juzhen1,zhen3[0],zhen3[1])
    jia3=random.choice(kongbian)
    jiadefen3=jaccard(G1,juzhen1,jia3[0],jia3[1])
    if zhendefen3>jiadefen3:
        defen3=defen3+1
    elif zhendefen3==jiadefen3:
        defen3=defen3+0.5
auc3=defen3/10000


zidian3={}
for i in newtest:
    defen_pc3=jaccard(G1,juzhen1,i[0],i[1])
    zidian3[i]=defen_pc3
d_order3=sorted(zidian3.items(),key=lambda x:x[1],reverse=True) 
d_order3[18][0] in testedgs
newfen3=0
for i in range(64):
    if d_order3[i][0] in testedgs:
        newfen3=newfen3+1
        
prec3=newfen3/64
        


##########------method4 srensen

srensen(G1, juzhen1, 1, 2)
defen4=0
for i in range(10000):
    zhen4=random.choice(testedgs)
    zhendefen4=srensen(G1,juzhen1,zhen4[0],zhen4[1])
    jia4=random.choice(kongbian)
    jiadefen4=srensen(G1,juzhen1,jia4[0],jia4[1])
    if zhendefen4>jiadefen4:
        defen4=defen4+1
    elif zhendefen4==jiadefen4:
        defen4=defen4+0.5
auc4=defen4/10000


zidian4={}
for i in newtest:
    defen_pc4=srensen(G1,juzhen1,i[0],i[1])
    zidian4[i]=defen_pc4
d_order4=sorted(zidian4.items(),key=lambda x:x[1],reverse=True) 
d_order4[18][0] in testedgs
newfen4=0
for i in range(64):
    if d_order4[i][0] in testedgs:
        newfen4=newfen4+1

prec4=newfen4/64
##########------method5 hpi

'''hpi(G1, juzhen, 1, 2)
defen5=0
for i in range(10000):
    zhen5=random.choice(testedgs)
    zhendefen5=hpi(G1,juzhen1,zhen5[0],zhen5[1])
    jia5=random.choice(kongbian)
    jiadefen5=hpi(G1,juzhen1,jia5[0],jia5[1])
    if zhendefen5>jiadefen5:
        defen5=defen5+1
    elif zhendefen5==jiadefen5:
        defen5=defen5+0.5
auc5=defen5/10000'''

##########------method6 hdi
hdi(G1, juzhen1, 1, 2)
defen6=0
for i in range(10000):
    zhen6=random.choice(testedgs)
    zhendefen6=hdi(G1,juzhen1,zhen6[0],zhen6[1])
    jia6=random.choice(kongbian)
    jiadefen6=hdi(G1,juzhen1,jia6[0],jia6[1])
    if zhendefen6>jiadefen6:
        defen6=defen6+1
    elif zhendefen6==jiadefen6:
        defen6=defen6+0.5
auc6=defen6/10000

zidian6={}
for i in newtest:
    defen_pc6=hdi(G1,juzhen1,i[0],i[1])
    zidian6[i]=defen_pc6
d_order6=sorted(zidian6.items(),key=lambda x:x[1],reverse=True) 
d_order6[18][0] in testedgs
newfen6=0
for i in range(64):
    if d_order6[i][0] in testedgs:
        newfen6=newfen6+1
        print(i)
prec6=newfen6/64

##########------method7 lhni
'''lhni(G1, juzhen1, 1, 2)
defen7=0
for i in range(10000):
    zhen7=random.choice(testedgs)
    zhendefen7=lhni(G1,juzhen1,zhen7[0],zhen7[1])
    jia7=random.choice(kongbian)
    jiadefen7=lhni(G1,juzhen1,jia7[0],jia7[1])
    if zhendefen7>jiadefen7:
        defen7=defen7+1
    elif zhendefen7==jiadefen7:
        defen7=defen7+0.5
auc7=defen7/10000'''

##########------method8 AA
AA(G1, juzhen1, 1, 3)
defen8=0
for i in range(10000):
    zhen8=random.choice(testedgs)
    zhendefen8=AA(G1,juzhen1,zhen8[0],zhen8[1])
    jia8=random.choice(kongbian)
    jiadefen8=AA(G1,juzhen1,jia8[0],jia8[1])
    if zhendefen8>jiadefen8:
        defen8=defen8+1
    elif zhendefen8==jiadefen8:
        defen8=defen8+0.5
auc8=defen8/10000   

zidian8={}
for i in newtest:
    defen_pc8=AA(G1,juzhen1,i[0],i[1])
    zidian8[i]=defen_pc8
d_order8=sorted(zidian8.items(),key=lambda x:x[1],reverse=True) 
d_order8[18][0] in testedgs
newfen8=0
for i in range(64):
    if d_order8[i][0] in testedgs:
        newfen8=newfen8+1
prec8=newfen8/64

##########------method9 RA
defen9=0
for i in range(10000):
    zhen9=random.choice(testedgs)
    zhendefen9=RA(G1,juzhen1,zhen9[0],zhen9[1])
    jia9=random.choice(kongbian)
    jiadefen9=RA(G1,juzhen1,jia9[0],jia9[1])
    if zhendefen9>jiadefen9:
        defen9=defen9+1
    elif zhendefen9==jiadefen9:
        defen9=defen9+0.5
auc9=defen9/10000 

zidian9={}
for i in newtest:
    defen_pc9=RA(G1,juzhen1,i[0],i[1])
    zidian9[i]=defen_pc9
d_order9=sorted(zidian9.items(),key=lambda x:x[1],reverse=True) 
d_order9[18][0] in testedgs
newfen9=0
for i in range(64):
    if d_order9[i][0] in testedgs:
        newfen9=newfen9+1
        
prec9=newfen9/64
 
##########------method10 PA
defen10=0
for i in range(10000):
    zhen10=random.choice(testedgs)
    zhendefen10=PA(G1,juzhen1,zhen10[0],zhen10[1])
    jia10=random.choice(kongbian)
    jiadefen10=PA(G1,juzhen1,jia10[0],jia10[1])
    if zhendefen10>jiadefen10:
        defen10=defen10+1
    elif zhendefen10==jiadefen10:
        defen10=defen10+0.5
auc10=defen10/10000 

zidian10={}
for i in newtest:
    defen_pc10=PA(G1,juzhen1,i[0],i[1])
    zidian10[i]=defen_pc10
d_order10=sorted(zidian10.items(),key=lambda x:x[1],reverse=True) 
d_order10[18][0] in testedgs
newfen10=0
for i in range(64):
    if d_order10[i][0] in testedgs:
        newfen10=newfen10+1
        
prec10=newfen10/64

##########------method11 CC
defen11=0
for i in range(10000):
    zhen11=random.choice(testedgs)
    zhendefen11=CC(G1,juzhen1,zhen11[0],zhen11[1])
    jia11=random.choice(kongbian)
    jiadefen11=CC(G1,juzhen1,jia11[0],jia11[1])
    if zhendefen11>jiadefen11:
        defen11=defen11+1
    elif zhendefen11==jiadefen11:
        defen11=defen11+0.5
auc11=defen11/10000 

zidian11={}
for i in newtest:
    defen_pc11=CC(G1,juzhen1,i[0],i[1])
    zidian11[i]=defen_pc11
d_order11=sorted(zidian11.items(),key=lambda x:x[1],reverse=True) 
d_order11[18][0] in testedgs
newfen11=0
for i in range(64):
    if d_order11[i][0] in testedgs:
        newfen11=newfen11+1
        
prec11=newfen11/64

##########------method12 BC
defen12=0
for i in range(10000):
    zhen12=random.choice(testedgs)
    zhendefen12=BC(G1,juzhen1,zhen12[0],zhen12[1])
    jia12=random.choice(kongbian)
    jiadefen12=BC(G1,juzhen1,jia12[0],jia12[1])
    if zhendefen12>jiadefen12:
        defen12=defen12+1
    elif zhendefen12==jiadefen12:
        defen12=defen12+0.5
auc12=defen12/10000 

zidian12={}
for i in newtest:
    defen_pc12=BC(G1,juzhen1,i[0],i[1])
    zidian12[i]=defen_pc12
d_order12=sorted(zidian12.items(),key=lambda x:x[1],reverse=True) 
d_order12[18][0] in testedgs
newfen12=0
for i in range(64):
    if d_order12[i][0] in testedgs:
        newfen12=newfen12+1
        
prec12=newfen12/64
