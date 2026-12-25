
class solution:
    def cizhuan(self,n:int):
        spend = [0,1,2,3]
        reward = [0,1,1,2]
        path = []
        ans = []
        def dfs(cur,cursum,path):
            if cursum == n:
                ans.append(path[:])
                return
            if cursum > n:
                return 
            for i in range(1,4):
                path.append(spend[i])
                dfs(i,cursum+spend[i],path)
                path.pop()
        for i in range(1,4):
            path.append(spend[i])
            dfs(i,spend[i],path)
            path.pop()
        count = 0
        for i in range(len(ans)):
            cur = 0
            for j in range(len(ans[i])):
                cur *= reward[ans[i][j]]
            count += cur
        return count
if __name__ == "__main__":
    s = solution()
    print(s.cizhuan(3))
