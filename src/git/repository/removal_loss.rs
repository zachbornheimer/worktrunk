//! What removing a worktree would lose: the one list every removal gate reads.
//!
//! `wt remove`, `wt merge` and `wt step prune` ask here twice, while planning
//! and again once their hooks have run, so a new kind of loss is added here
//! rather than beside one of them. Two checks cover it:
//!
//! - [`WorkingTree::ensure_own_work_kept`]: what the worktree itself holds.
//!   `--force` waives this one, and [`stage_worktree_removal`] backs it up
//!   first. [`WorkingTree::ensure_nested_clones_kept`] refuses over what that
//!   backup can't hold.
//! - [`Repository::ensure_nested_work_kept`]: what a worktree inside its
//!   directory holds. `--force` doesn't waive this one. It waives the changes of
//!   the worktree it names, and an untracked nested worktree makes it necessary
//!   even when nothing is at risk.
//!
//! [`stage_worktree_removal`]: crate::git::stage_worktree_removal

use std::collections::HashSet;
use std::path::{Path, PathBuf};

use anyhow::Context;
use dunce::canonicalize;

use super::{GitError, Repository, TempIndex, WorkingTree};
use crate::git::{git_path_from_bytes, git_path_from_output, path_dir_name};

/// Something a worktree holds that deleting its directory would lose.
#[derive(Debug, Clone)]
pub enum LostWork {
    /// `git worktree lock`, with its reason if one was given.
    Locked(Option<String>),
    /// `git status --porcelain` lines.
    UncommittedChanges(Vec<String>),
    /// Commits of a detached worktree that no ref holds.
    Commits(Box<UnreferencedCommits>),
    /// Commits made in this submodule that no remote-tracking branch has.
    SubmoduleCommits(Submodule),
    /// A separate repository, as a clone made in the worktree leaves, with
    /// changes or commits that are nowhere else.
    Clone,
    /// The repository both worktrees belong to.
    Repository,
}

/// A submodule whose repository goes with the worktree.
#[derive(Debug, Clone)]
pub struct Submodule {
    /// Its path in the worktree, or its name in git's store with no checkout.
    pub name: String,
    /// The checkout, or without one the repository.
    pub path: PathBuf,
}

/// What a commit pushed or fetched is reachable from.
const REMOTES: [&str; 3] = ["--not", "--remotes", "--"];

/// A detached worktree's commits that are on no branch or tag, nor integrated.
#[derive(Debug, Clone)]
pub struct UnreferencedCommits {
    pub count: usize,
    /// The newest of them, one `git log --oneline` line each.
    pub log: String,
    /// The commits that keeping would hold them all, HEAD first if it is one.
    pub tips: Vec<String>,
    /// The first tip, abbreviated, unless it is HEAD.
    pub start: Option<String>,
}

impl LostWork {
    /// What the worktree "has" or "is", to follow its name in a message.
    pub fn description(&self) -> String {
        match self {
            Self::Locked(Some(reason)) => format!("is locked ({reason})"),
            Self::Locked(None) => "is locked".to_string(),
            Self::UncommittedChanges(_) => "has uncommitted changes".to_string(),
            Self::Commits(commits) => {
                let count = commits.count;
                let noun = if count == 1 { "commit" } else { "commits" };
                format!("has {count} {noun} on no branch or tag")
            }
            Self::SubmoduleCommits(submodule) => {
                format!(
                    "has commits on no remote branch in submodule {}",
                    submodule.name
                )
            }
            Self::Clone => "has changes or commits of its own".to_string(),
            Self::Repository => "holds this repository".to_string(),
        }
    }
}

impl Repository {
    /// A worktree inside `path` that is locked or holds work deleting it would
    /// lose, or this repository itself, with what is lost.
    pub fn nested_work(&self, path: &Path) -> anyhow::Result<Option<(PathBuf, LostWork)>> {
        let common_dir = self.git_common_dir();
        if common_dir.starts_with(canonicalize(path)?) {
            let repository = match common_dir.parent() {
                Some(parent) if common_dir.ends_with(".git") => parent,
                _ => common_dir,
            };
            return Ok(Some((repository.to_path_buf(), LostWork::Repository)));
        }
        for nested in self.worktrees_nested_in(path)? {
            // With its `.git` gone, git would answer for the enclosing worktree.
            if nested.join(".git").exists()
                && let Some(work) = self.worktree_at(&nested).work_lost_with_directory()?
            {
                return Ok(Some((nested, work)));
            }
        }
        Ok(None)
    }

    /// Refuse to remove the worktree at `path`, on `branch`, over any
    /// [`Self::nested_work`]. Other nested worktrees are deleted along with
    /// `path`, as `git worktree remove` does.
    pub fn ensure_nested_work_kept(&self, path: &Path, branch: Option<&str>) -> anyhow::Result<()> {
        match self.nested_work(path)? {
            Some((nested, work)) => Err(GitError::RemovalLosesWork {
                name: branch.unwrap_or_else(|| path_dir_name(path)).to_string(),
                path: path.to_path_buf(),
                nested: Some(nested),
                work,
            }
            .into()),
            None => Ok(()),
        }
    }
}

impl WorkingTree<'_> {
    /// Refuse to remove this worktree, on `branch`, over work of its own.
    pub fn ensure_own_work_kept(&self, branch: Option<&str>) -> anyhow::Result<()> {
        self.ensure_clean("remove worktree", branch, true)?;
        match self.commits_lost_with_directory()? {
            Some(work) => Err(GitError::RemovalLosesWork {
                name: branch
                    .unwrap_or_else(|| path_dir_name(self.path()))
                    .to_string(),
                path: self.path().to_path_buf(),
                nested: None,
                work,
            }
            .into()),
            None => Ok(()),
        }
    }

    /// Refuse to remove this worktree with `--force` over a repository inside it
    /// whose uncommitted changes, or commits on none of its remotes, exist
    /// nowhere else. `index`, the backup about to be made or, with nothing to
    /// back up, a copy of the worktree's own, records it as a gitlink, which is
    /// only a commit id.
    ///
    /// Two kinds of gitlink are left out: a submodule, whose contents `--force`
    /// is documented to discard, and a worktree of this repository, whose
    /// commits outlive it. Both keep their git dir in this repository's.
    pub(crate) fn ensure_nested_clones_kept(&self, index: &TempIndex) -> anyhow::Result<()> {
        let root = self.root()?;
        let entries = index.run_command_output(["ls-files", "--stage", "-z"])?;
        for entry in entries.stdout.split(|byte| *byte == 0) {
            let Some(tab) = entry.iter().position(|byte| *byte == b'\t') else {
                continue;
            };
            let path = root.join(git_path_from_bytes(&entry[tab + 1..])?);
            if !entry.starts_with(b"160000 ") || !path.join(".git").exists() {
                continue;
            }
            // Not `Repository::at`, which honours an inherited `GIT_DIR`.
            let clone = self.repo().worktree_at(&path);
            let git_dir = clone.git_dir()?;
            if git_dir.starts_with(self.repo().git_common_dir()) {
                continue;
            }
            let reaches_local_commit = |args: &[&str]| -> anyhow::Result<bool> {
                let args = [&["rev-list", "--max-count=1"], args].concat();
                Ok(!clone.run_command(&args)?.is_empty())
            };
            // A worktree of another repository leaves its commits there. A tag
            // accounts for HEAD, since a clone made at one has no remote branch,
            // but not for a branch, whose commits may be tagged before a push.
            // `refs/stash` as a glob would mean `refs/stash/*`.
            let has_local_commits = git_dir.starts_with(&root)
                && (reaches_local_commit(&[
                    "--branches",
                    "--glob=refs/stas[h]",
                    "--not",
                    "--remotes",
                ])? || reaches_local_commit(&["HEAD", "--not", "--remotes", "--tags"])?);
            if has_local_commits || !clone.dirty_files()?.is_empty() {
                return Err(GitError::RemovalLosesWork {
                    name: self
                        .read_branch()
                        .unwrap_or_else(|| path_dir_name(&root).to_string()),
                    path: root,
                    nested: Some(path),
                    work: LostWork::Clone,
                }
                .into());
            }
        }
        Ok(())
    }

    fn work_lost_with_directory(&self) -> anyhow::Result<Option<LostWork>> {
        if let Some(reason) = self.lock_reason()? {
            return Ok(Some(LostWork::Locked(reason)));
        }
        let dirty_files = self.dirty_files()?;
        if !dirty_files.is_empty() {
            return Ok(Some(LostWork::UncommittedChanges(dirty_files)));
        }
        self.commits_lost_with_directory()
    }

    fn commits_lost_with_directory(&self) -> anyhow::Result<Option<LostWork>> {
        if let Some(commits) = self.unreferenced_commits()? {
            return Ok(Some(LostWork::Commits(Box::new(commits))));
        }
        Ok(self
            .submodule_with_own_commits()?
            .map(LostWork::SubmoduleCommits))
    }

    /// The first submodule with a commit or stash made in it that no
    /// remote-tracking ref reaches.
    ///
    /// Reachability alone would refuse too much: a pin that `git submodule
    /// update` fetched by id, as in a shallow submodule, is on no
    /// remote-tracking ref either. That one entered the submodule's HEAD reflog
    /// by a clone or checkout, and a commit made there by something else.
    /// Commits this doesn't recognize, such as those only a reflog holds, get
    /// the warning of [`Self::submodules_with_local_commits`].
    pub fn submodule_with_own_commits(&self) -> anyhow::Result<Option<Submodule>> {
        for git_dir in self.submodule_git_dirs()? {
            // `[h]` since `refs/stash` as a glob would mean `refs/stash/*`.
            let stash = "--glob=refs/stas[h]";
            let tips = ["HEAD", "--branches", "--tags", stash];
            let unpushed = self.submodule_git(
                &git_dir,
                &[&["rev-list", "--ignore-missing"], &tips[..], &REMOTES].concat(),
            )?;
            if unpushed.is_empty() {
                continue;
            }
            let unpushed: HashSet<&str> = unpushed.lines().collect();
            let log = [
                "log",
                "-g",
                "--no-show-signature",
                "--format=%H %gs",
                "HEAD",
            ];
            let reflogs = self.submodule_git(&git_dir, &[&log[..], &[stash, "--"]].concat())?;
            let made_here = reflogs.lines().any(|line| {
                let (commit, action) = line.split_once(' ').unwrap_or((line, ""));
                let fetched = ["clone:", "checkout:", "branch:", "reset:"]
                    .iter()
                    .any(|prefix| action.starts_with(prefix));
                !fetched && unpushed.contains(commit)
            });
            if made_here {
                return Ok(Some(self.submodule(git_dir)?));
            }
        }
        Ok(None)
    }

    /// Submodules holding commits that no remote-tracking ref reaches.
    /// Reflog-only commits count: removing the worktree deletes a module store
    /// along with them. A shallow or SHA-fetched pin can report commits a remote
    /// does hold.
    pub fn submodules_with_local_commits(&self) -> anyhow::Result<Vec<Submodule>> {
        let mut found = Vec::new();
        for git_dir in self.submodule_git_dirs()? {
            let args = ["rev-list", "--max-count=1", "--all", "--reflog"];
            let commits = self.submodule_git(&git_dir, &[&args[..], &REMOTES].concat())?;
            if !commits.is_empty() {
                found.push(self.submodule(git_dir)?);
            }
        }
        Ok(found)
    }

    /// The submodule repositories that go with this worktree, nested ones
    /// included. Git keeps them in this worktree's git dir, also after `git
    /// submodule deinit` and where the branch no longer has the submodule, so
    /// that is where to look. `git submodule foreach` misses those, and stops at
    /// a gitlink that `.gitmodules` doesn't map. A submodule added from an
    /// existing clone, or a clone committed by mistake, keeps its repository in
    /// the worktree instead.
    fn submodule_git_dirs(&self) -> anyhow::Result<Vec<PathBuf>> {
        let root = self.root()?;
        let mut pending = vec![self.git_dir()?.join("modules")];
        let mut found = Vec::new();
        let entries =
            self.run_command_bytes(&["ls-files", "--stage", "--full-name", "-z", "--", ":/"])?;
        for entry in entries.split(|byte| *byte == 0) {
            if entry.starts_with(b"160000 ")
                && let Some(tab) = entry.iter().position(|byte| *byte == b'\t')
            {
                let git_dir = root
                    .join(git_path_from_bytes(&entry[tab + 1..])?)
                    .join(".git");
                if git_dir.is_dir() {
                    pending.push(git_dir);
                }
            }
        }
        while let Some(dir) = pending.pop() {
            // A submodule's name can contain a slash, so one may be further down.
            if dir.join("HEAD").is_file() && dir.join("objects").is_dir() {
                pending.push(dir.join("modules"));
                found.push(dir);
            } else if dir.is_dir() {
                for entry in std::fs::read_dir(&dir)
                    .with_context(|| format!("Failed to read {}", dir.display()))?
                {
                    let entry = entry?;
                    if entry.file_type()?.is_dir() {
                        pending.push(entry.path());
                    }
                }
            }
        }
        found.sort();
        Ok(found)
    }

    /// Run git on a submodule's repository. Its `core.worktree` names a checkout
    /// that may be gone, which git would fail on.
    fn submodule_git(&self, git_dir: &Path, args: &[&str]) -> anyhow::Result<String> {
        self.repo()
            .worktree_at(git_dir)
            .run_command(&[&["--git-dir=.", "--work-tree=."], args].concat())
    }

    /// Name the submodule at `git_dir` by its checkout, if it has one.
    fn submodule(&self, git_dir: PathBuf) -> anyhow::Result<Submodule> {
        let root = self.root()?;
        let checkout = if git_dir.ends_with(".git") {
            git_dir.parent().map(Path::to_path_buf)
        } else {
            let configured = self.repo().worktree_at(&git_dir).run_command_output(&[
                "config",
                "--file",
                "config",
                "core.worktree",
            ])?;
            // Unset, as `git submodule deinit` leaves it, exits 1.
            configured
                .status
                .success()
                .then(|| git_path_from_output(&configured.stdout))
                .transpose()?
                .and_then(|configured| canonicalize(git_dir.join(configured)).ok())
                .filter(|path| path.join(".git").exists())
        };
        let (path, relative_to) = match checkout {
            Some(path) => (path, root),
            None => (git_dir, self.git_dir()?.join("modules")),
        };
        let name = path.strip_prefix(&relative_to).unwrap_or(&path);
        Ok(Submodule {
            name: name.to_string_lossy().into_owned(),
            path,
        })
    }

    /// The commits of a detached HEAD that go with this worktree. A branch holds
    /// its own, so there only an autostash can count.
    ///
    /// One of [`Self::detached_tips`] has such commits when no ref holds them,
    /// unless their content is in the default branch, the same rule that decides
    /// whether a branch is safe to delete. Commits that only HEAD's reflog still
    /// holds, left behind by an earlier checkout, aren't looked for.
    pub fn unreferenced_commits(&self) -> anyhow::Result<Option<UnreferencedCommits>> {
        // Some refs don't count as holding a commit. Git keeps the bisect,
        // rewritten and worktree refs per worktree, so they go too. The stash
        // goes when it is popped, and the next backup moves a wt-backup ref on.
        const NOT_HELD: [&str; 7] = [
            "--not",
            "--exclude=refs/bisect/*",
            "--exclude=refs/rewritten/*",
            "--exclude=refs/stash",
            "--exclude=refs/worktree/*",
            "--exclude=refs/wt-backup/*",
            "--glob=refs/*",
        ];
        let count = |tips: &[&str]| -> anyhow::Result<usize> {
            self.run_command(&[&["rev-list", "--count"], tips, &NOT_HELD].concat())?
                .trim()
                .parse()
                .context("Failed to parse commit count")
        };

        let mut tips = Vec::new();
        for tip in self.detached_tips()? {
            if count(&[&tip])? > 0 && !self.is_integrated(&tip)? {
                tips.push(tip);
            }
        }
        // Where `--autostash` put uncommitted changes until the operation ends.
        let git_dir = self.git_dir()?;
        tips.extend(
            [
                "rebase-merge/autostash",
                "rebase-apply/autostash",
                "MERGE_AUTOSTASH",
            ]
            .into_iter()
            .filter_map(|file| std::fs::read_to_string(git_dir.join(file)).ok())
            .map(|stash| stash.trim().to_string()),
        );
        let refs: Vec<&str> = tips.iter().map(String::as_str).collect();
        let Some(first) = refs.first() else {
            return Ok(None);
        };

        const SHOWN: usize = 10;
        let total = count(&refs)?;
        let limit = format!("-{SHOWN}");
        let args = [
            "log",
            "--oneline",
            "--no-decorate",
            "--no-show-signature",
            "--color=never",
            &limit,
        ];
        let mut log = self
            .run_command(&[&args, &refs[..], &NOT_HELD].concat())?
            .trim_end()
            .to_string();
        if total > SHOWN {
            log.push_str(&format!("\n… and {} more", total - SHOWN));
        }
        let at_head = self.head_sha()?.as_deref() == Some(*first);
        let start = (!at_head)
            .then(|| self.repo().short_sha(first))
            .transpose()?;
        Ok(Some(UnreferencedCommits {
            count: total,
            log,
            start,
            tips,
        }))
    }

    /// The commits this worktree is at while HEAD is detached: HEAD, and where a
    /// rebase or bisect in progress began, which it returns to when aborted.
    /// Empty on a branch, and for a tip whose commit is missing.
    ///
    /// HEAD itself is asked, not the worktree list: during a rebase that list
    /// names the branch being rebased, which holds none of the new commits.
    pub fn detached_tips(&self) -> anyhow::Result<Vec<String>> {
        let on_branch = self.run_command_output(&["symbolic-ref", "--quiet", "HEAD"])?;
        if on_branch.status.success() {
            return Ok(Vec::new());
        }
        let git_dir = self.git_dir()?;
        let starts = [
            "rebase-merge/orig-head",
            "rebase-apply/orig-head",
            "BISECT_START",
        ]
        .into_iter()
        .filter_map(|file| std::fs::read_to_string(git_dir.join(file)).ok())
        .map(|start| start.trim().to_string());
        let mut tips: Vec<String> = Vec::new();
        for revision in std::iter::once("HEAD".to_string()).chain(starts) {
            let revision = format!("{revision}^{{commit}}");
            let output = self.run_command_output(&[
                "rev-parse",
                "--verify",
                "--quiet",
                "--end-of-options",
                &revision,
            ])?;
            let tip = String::from_utf8_lossy(&output.stdout).trim().to_string();
            if output.status.success() && !tips.contains(&tip) {
                tips.push(tip);
            }
        }
        Ok(tips)
    }

    /// Whether the default branch has the content of `commit`. No verdict, as
    /// when the default branch is gone, reads as no.
    fn is_integrated(&self, commit: &str) -> anyhow::Result<bool> {
        let Some(default_branch) = self.repo().default_branch() else {
            return Ok(false);
        };
        let snapshot = self.repo().capture_refs()?;
        Ok(matches!(
            self.repo()
                .integration_reason(&snapshot, commit, &default_branch),
            Ok((_, Some(_)))
        ))
    }
}
