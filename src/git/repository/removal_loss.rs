//! What removing a worktree would lose: the one list every removal gate reads.
//!
//! `wt remove`, `wt merge` and `wt step prune` ask here twice, while planning
//! and again once their hooks have run, so a new kind of loss is added here
//! rather than beside one of them. `--force` waives both checks that cover it:
//!
//! - [`WorkingTree::ensure_own_work_kept`]: what the worktree itself holds.
//!   [`stage_worktree_removal`] backs up what it can first.
//! - [`Repository::ensure_nested_work_kept`]: what a worktree inside its
//!   directory holds.
//!
//! [`stage_worktree_removal`]: crate::git::stage_worktree_removal

use std::ffi::OsStr;
use std::path::{Path, PathBuf};

use dunce::canonicalize;

use super::{GitError, Repository, WorkingTree, path_to_logging_context};
use crate::git::{CommandError, path_dir_name};
use crate::shell_exec::Cmd;

/// Something a worktree holds that deleting its directory would lose.
#[derive(Debug, Clone)]
pub enum LostWork {
    /// `git worktree lock`, with its reason if one was given.
    Locked(Option<String>),
    /// `git status --porcelain` lines.
    UncommittedChanges(Vec<String>),
    /// Commits on a detached HEAD that no ref reaches.
    Commits,
    /// The repository both worktrees belong to.
    Repository,
}

impl LostWork {
    /// What the worktree "has" or "is", to follow its name in a message.
    pub fn description(&self) -> String {
        match self {
            Self::Locked(Some(reason)) => format!("is locked ({reason})"),
            Self::Locked(None) => "is locked".to_string(),
            Self::UncommittedChanges(_) => "has uncommitted changes".to_string(),
            Self::Commits => "has commits on no branch".to_string(),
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
            Some((nested, work)) => Err(GitError::NestedWorkLost {
                name: branch.unwrap_or_else(|| path_dir_name(path)).to_string(),
                nested,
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
        self.ensure_clean("remove worktree", branch, true)
    }

    fn work_lost_with_directory(&self) -> anyhow::Result<Option<LostWork>> {
        if let Some(reason) = self.lock_reason()? {
            return Ok(Some(LostWork::Locked(reason)));
        }
        let dirty_files = self.dirty_files()?;
        if !dirty_files.is_empty() {
            return Ok(Some(LostWork::UncommittedChanges(dirty_files)));
        }
        Ok(self
            .has_unreferenced_commits()?
            .then_some(LostWork::Commits))
    }

    /// Whether HEAD is detached at a commit no ref reaches. A branch keeps its
    /// commits when its worktree goes; a detached HEAD may be all that holds its
    /// own. Asked from the common directory, since a worktree also lists its own
    /// `refs/bisect/*`, which go with it.
    fn has_unreferenced_commits(&self) -> anyhow::Result<bool> {
        if self.read_branch().is_some() {
            return Ok(false);
        }
        let Some(head) = self.head_sha()? else {
            return Ok(false);
        };
        let mut args: Vec<&OsStr> =
            vec!["--git-dir".as_ref(), self.repo().git_common_dir().as_ref()];
        args.extend(["for-each-ref", "--count=1", "--contains", &head].map(OsStr::new));
        let output = Cmd::new("git")
            .args(args)
            .context(path_to_logging_context(self.path()))
            .run()?;
        if !output.status.success() {
            let args = ["for-each-ref", "--contains", &head];
            return Err(CommandError::from_failed_output("git", &args, &output).into());
        }
        Ok(output.stdout.is_empty())
    }
}
