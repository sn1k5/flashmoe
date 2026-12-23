# CI 模板

`github-actions-cpu.yml` 是 CPU 参考测试的 GitHub Actions 模板。

需要启用时，在具有工作流修改权限的本地克隆中执行：

```bash
mkdir -p .github/workflows
cp ci/github-actions-cpu.yml .github/workflows/cpu.yml
git add .github/workflows/cpu.yml
git commit -m "Enable CPU reference CI"
git push
```

GitHub 对通过 Personal Access Token 新增或修改 Actions 工作流有单独权限要求。模板放在 `ci/` 是为了让不具备该权限的推送也能完整保留 CI 配置，同时不谎称 Actions 已在远端启用。
