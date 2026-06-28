// Package cascadeclose implements `gh issue cascade-close`: discover an issue
// dependency tree (sub-issues + blocked-by + resolving PRs) and close it in
// dependency order, bounded-concurrently, leaving an audit comment on each.
package cascadeclose

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/MakeNowJust/heredoc"
	"github.com/cli/cli/v2/api"
	"github.com/cli/cli/v2/internal/ghrepo"
	"github.com/cli/cli/v2/pkg/cmd/issue/shared"
	"github.com/cli/cli/v2/pkg/cmdutil"
	"github.com/cli/cli/v2/pkg/iostreams"
	"github.com/spf13/cobra"
)

// CascadeCloseOptions holds everything cascadeCloseRun needs. The exported
// fields mirror the flags; the unexported ones are seams the tests inject.
type CascadeCloseOptions struct {
	HttpClient func() (*http.Client, error)
	IO         *iostreams.IOStreams
	BaseRepo   func() (ghrepo.Interface, error)

	RootIssues    []int
	MaxWorkers    int
	RequireMerged bool
	Reason        string
	GraphFile     string
	DryRun        bool
	JSON          bool

	// test seams
	ctx         context.Context
	backoffBase time.Duration                              // base for exponential retry backoff
	maxAttempts int                                        // close/comment attempts on rate-limit
	sleep       func(context.Context, time.Duration) error // overridable sleep
}

func NewCmdCascadeClose(f *cmdutil.Factory, runF func(*CascadeCloseOptions) error) *cobra.Command {
	opts := &CascadeCloseOptions{
		IO:         f.IOStreams,
		HttpClient: f.HttpClient,
	}
	var reason string

	cmd := &cobra.Command{
		Use:   "cascade-close {<number> | <url>}...",
		Short: "Close an issue dependency tree in dependency order",
		Long: heredoc.Doc(`
			Discover the dependency graph rooted at one or more issues — sub-issues,
			blocked-by edges, and resolving pull requests — then close every issue in
			dependency order, in parallel where the graph allows, leaving an audit
			comment on each.
		`),
		Example: heredoc.Doc(`
			# Close issue #13 and everything it depends on
			$ gh issue cascade-close 13

			# Only close issues whose resolving PRs have merged, 8 at a time
			$ gh issue cascade-close 13 --require-merged --max-workers 8

			# Preview the plan without mutating anything
			$ gh issue cascade-close 13 --dry-run
		`),
		Args: cobra.MinimumNArgs(1),
		RunE: func(cmd *cobra.Command, args []string) error {
			issueNumbers, baseRepo, err := shared.ParseIssuesFromArgs(args)
			if err != nil {
				return err
			}
			if repo, present := baseRepo.Value(); present {
				opts.BaseRepo = func() (ghrepo.Interface, error) { return repo, nil }
			} else {
				opts.BaseRepo = f.BaseRepo
			}
			opts.RootIssues = issueNumbers

			switch reason {
			case "", "completed":
				opts.Reason = "completed"
			case "not-planned":
				opts.Reason = "not-planned"
			default:
				return cmdutil.FlagErrorf("invalid value for --reason: %q (want completed or not-planned)", reason)
			}

			opts.ctx = cmd.Context()
			if runF != nil {
				return runF(opts)
			}
			return cascadeCloseRun(opts)
		},
	}

	cmd.Flags().IntVar(&opts.MaxWorkers, "max-workers", 4, "Maximum issues being closed concurrently")
	cmd.Flags().BoolVar(&opts.RequireMerged, "require-merged", false, "Only close an issue once every resolving pull request has merged")
	cmd.Flags().StringVar(&reason, "reason", "completed", "Close reason: completed or not-planned")
	cmd.Flags().StringVar(&opts.GraphFile, "graph", "", "Read the dependency graph from a JSON `file` (- for stdin) instead of the API")
	cmd.Flags().BoolVar(&opts.DryRun, "dry-run", false, "Print the plan without commenting or closing")
	cmd.Flags().BoolVar(&opts.JSON, "json", false, "Emit a machine-readable JSON report")

	return cmd
}

// ───────────────────────── graph model ─────────────────────────

type prRef struct {
	number int
	merged bool // known from API discovery; fetched for --graph under --require-merged
}

type node struct {
	number int
	deps   []int // direct dependencies (sub-issues ∪ blocked-by), ascending, unique
	prs    []prRef
}

type graph struct {
	nodes map[int]*node
}

func (g *graph) get(n int) *node {
	if g.nodes[n] == nil {
		g.nodes[n] = &node{number: n}
	}
	return g.nodes[n]
}

// ───────────────────────── run ─────────────────────────

func cascadeCloseRun(opts *CascadeCloseOptions) error {
	if opts.ctx == nil {
		opts.ctx = context.Background()
	}
	if opts.backoffBase == 0 {
		opts.backoffBase = 200 * time.Millisecond
	}
	if opts.maxAttempts == 0 {
		opts.maxAttempts = 4
	}
	if opts.sleep == nil {
		opts.sleep = sleepCtx
	}

	if opts.MaxWorkers < 1 {
		return cmdutil.FlagErrorf("--max-workers must be >= 1")
	}

	stateReason, reasonText, err := normalizeReason(opts.Reason)
	if err != nil {
		return err
	}

	httpClient, err := opts.HttpClient()
	if err != nil {
		return err
	}
	baseRepo, err := opts.BaseRepo()
	if err != nil {
		return err
	}
	client := &apiClient{gql: api.NewClientFromHTTP(httpClient), repo: baseRepo}

	// 1) Build the in-scope graph.
	g, err := opts.buildGraph(client)
	if err != nil {
		return err
	}

	inScope := scopeClosure(g, opts.RootIssues)
	if len(inScope) == 0 {
		return cmdutil.FlagErrorf("no issues in scope")
	}

	// 2) Validate references + detect cycles via a global topological sort.
	if err := validateRefs(g, inScope); err != nil {
		return err
	}
	order, err := topoOrder(g, inScope)
	if err != nil {
		return err
	}
	orderIndex := make(map[int]int, len(order))
	for i, n := range order {
		orderIndex[n] = i
	}

	// 3) Dry run: print the plan and stop before any mutation.
	if opts.DryRun {
		opts.printPlan(g, order, orderIndex, inScope, reasonText)
		return nil
	}

	// 4) Close the tree, then 5) report.
	reports := opts.execute(client, g, inScope, order, orderIndex, stateReason, reasonText)
	return opts.report(reports)
}

func normalizeReason(reason string) (stateReason, text string, err error) {
	switch reason {
	case "", "completed":
		return "COMPLETED", "completed", nil
	case "not-planned":
		return "NOT_PLANNED", "not planned", nil
	default:
		return "", "", cmdutil.FlagErrorf("invalid value for --reason: %q", reason)
	}
}

// ───────────────────────── graph building ─────────────────────────

func (opts *CascadeCloseOptions) buildGraph(client *apiClient) (*graph, error) {
	if opts.GraphFile != "" {
		return opts.loadGraphFile()
	}
	return discover(opts.ctx, client, opts.RootIssues)
}

type graphFileTask struct {
	Number       int   `json:"number"`
	Dependencies []int `json:"dependencies"`
	ResolvedBy   *int  `json:"resolvedBy"`
}

type graphFile struct {
	Tasks []graphFileTask `json:"tasks"`
}

func (opts *CascadeCloseOptions) loadGraphFile() (*graph, error) {
	var r io.Reader
	if opts.GraphFile == "-" {
		if opts.IO != nil && opts.IO.In != nil {
			r = opts.IO.In
		} else {
			r = os.Stdin
		}
	} else {
		f, err := os.Open(opts.GraphFile)
		if err != nil {
			return nil, err
		}
		defer f.Close()
		r = f
	}
	var gf graphFile
	if err := json.NewDecoder(r).Decode(&gf); err != nil {
		return nil, fmt.Errorf("parsing --graph: %w", err)
	}
	g := &graph{nodes: map[int]*node{}}
	for _, t := range gf.Tasks {
		n := g.get(t.Number)
		n.deps = sortedUnique(t.Dependencies)
		if t.ResolvedBy != nil {
			n.prs = []prRef{{number: *t.ResolvedBy}}
		}
	}
	return g, nil
}

// discover walks the dependency tree from roots over the API. Discovery is
// sequential (reads), so the worker-pool peak reflects close concurrency only.
func discover(ctx context.Context, client *apiClient, roots []int) (*graph, error) {
	g := &graph{nodes: map[int]*node{}}
	seen := map[int]bool{}
	queue := append([]int(nil), roots...)
	for len(queue) > 0 {
		n := queue[0]
		queue = queue[1:]
		if seen[n] {
			continue
		}
		seen[n] = true
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		d, err := client.discover(ctx, n)
		if err != nil {
			return nil, err
		}
		nd := g.get(n)
		nd.deps = sortedUnique(d.deps)
		nd.prs = d.prs
		queue = append(queue, nd.deps...)
	}
	return g, nil
}

// ───────────────────────── scope / validation / topo ─────────────────────────

// scopeClosure returns the in-scope issue numbers: each root plus the transitive
// closure of its dependencies.
func scopeClosure(g *graph, roots []int) map[int]bool {
	in := map[int]bool{}
	var visit func(int)
	visit = func(n int) {
		if in[n] {
			return
		}
		in[n] = true
		if nd := g.nodes[n]; nd != nil {
			for _, d := range nd.deps {
				visit(d)
			}
		}
	}
	for _, r := range roots {
		visit(r)
	}
	return in
}

// validateRefs ensures every in-scope dependency exists as a node.
func validateRefs(g *graph, inScope map[int]bool) error {
	var missing []int
	for n := range inScope {
		nd := g.nodes[n]
		if nd == nil {
			missing = append(missing, n)
			continue
		}
		for _, d := range nd.deps {
			if g.nodes[d] == nil {
				missing = append(missing, d)
			}
		}
	}
	if len(missing) > 0 {
		return cmdutil.FlagErrorf("dependency graph references unknown issue(s): %s", joinNums(sortedUnique(missing)))
	}
	return nil
}

// topoOrder computes one global topological order via Kahn's algorithm, always
// choosing the smallest ready issue number next. A short order signals a cycle.
func topoOrder(g *graph, inScope map[int]bool) ([]int, error) {
	indeg := map[int]int{}
	for n := range inScope {
		indeg[n] = 0
	}
	for n := range inScope {
		for _, d := range g.nodes[n].deps {
			if inScope[d] {
				indeg[n]++ // n depends on d: edge d -> n
			}
		}
	}
	var ready []int
	for n, d := range indeg {
		if d == 0 {
			ready = append(ready, n)
		}
	}
	sort.Ints(ready)

	var order []int
	for len(ready) > 0 {
		n := ready[0]
		ready = ready[1:]
		order = append(order, n)
		for m := range inScope { // n closed: decrement everything that depends on n
			if !contains(g.nodes[m].deps, n) {
				continue
			}
			indeg[m]--
			if indeg[m] == 0 {
				ready = insertSorted(ready, m)
			}
		}
	}

	if len(order) != len(inScope) {
		return nil, fmt.Errorf("dependency graph has a cycle: %s", describeCycle(g, inScope, order))
	}
	return order, nil
}

// describeCycle names a cycle among the nodes Kahn could not emit.
func describeCycle(g *graph, inScope map[int]bool, emitted []int) string {
	done := map[int]bool{}
	for _, n := range emitted {
		done[n] = true
	}
	var stuck []int
	for n := range inScope {
		if !done[n] {
			stuck = append(stuck, n)
		}
	}
	sort.Ints(stuck)
	cur := stuck[0]
	var path []int
	onPath := map[int]bool{}
	for {
		if onPath[cur] {
			i := 0
			for path[i] != cur {
				i++
			}
			return joinNums(append(path[i:], cur))
		}
		onPath[cur] = true
		path = append(path, cur)
		next := -1
		for _, d := range g.nodes[cur].deps {
			if inScope[d] && !done[d] {
				next = d
				break
			}
		}
		if next == -1 {
			return joinNums(stuck)
		}
		cur = next
	}
}

// ───────────────────────── execution ─────────────────────────

type status string

const (
	statusClosed  status = "closed"
	statusSkipped status = "skipped"
	statusFailed  status = "failed"
)

type report struct {
	number    int
	status    status
	deps      []int
	prs       []int
	reason    string // close reason text, only when closed
	err       string // skip/fail explanation
	blockedBy int
}

func (opts *CascadeCloseOptions) execute(
	client *apiClient, g *graph, inScope map[int]bool,
	order []int, orderIndex map[int]int, stateReason, reasonText string,
) map[int]*report {
	ctx, cancel := context.WithCancel(opts.ctx)
	defer cancel()

	reports := make(map[int]*report, len(inScope))
	done := make(map[int]chan struct{}, len(inScope))
	for n := range inScope {
		reports[n] = &report{number: n, deps: g.nodes[n].deps, prs: prNums(g.nodes[n].prs)}
		done[n] = make(chan struct{})
	}

	sem := make(chan struct{}, opts.MaxWorkers)
	var wg sync.WaitGroup

	for n := range inScope {
		n := n
		wg.Add(1)
		go func() {
			defer wg.Done()
			defer close(done[n])
			rep := reports[n]

			// Wait for dependencies; find the nearest one that did not close.
			blocker := -1
			for _, d := range g.nodes[n].deps {
				select {
				case <-ctx.Done():
					rep.status = statusFailed
					rep.err = ctx.Err().Error()
					return
				case <-done[d]:
				}
				if reports[d].status != statusClosed {
					if blocker == -1 || d < blocker {
						blocker = d
					}
				}
			}

			if blocker != -1 {
				rep.status = statusSkipped
				rep.blockedBy = blocker
				rep.err = fmt.Sprintf("blocked by #%d", blocker)
				opts.withSlot(ctx, sem, func() {
					_ = client.comment(ctx, n, skipComment(blocker), opts)
				})
				return
			}

			// --require-merged gate (merge state may need a fetch in --graph mode).
			if opts.RequireMerged {
				ok, err := opts.ensureMerged(ctx, client, g.nodes[n])
				if err != nil {
					rep.status = statusFailed
					rep.err = err.Error()
					return
				}
				if !ok {
					rep.status = statusFailed
					rep.err = "resolving pull request not merged"
					return
				}
			}

			// Acquire a worker slot, then comment-before-close.
			err := opts.withSlotErr(ctx, sem, func() error {
				body := closeComment(g, n, orderIndex, inScope, reasonText)
				if err := client.comment(ctx, n, body, opts); err != nil {
					return err
				}
				return client.closeIssue(ctx, n, stateReason, opts)
			})
			if err != nil {
				rep.status = statusFailed
				rep.err = err.Error()
				return
			}
			rep.status = statusClosed
			rep.reason = reasonText
		}()
	}

	wg.Wait()
	return reports
}

func (opts *CascadeCloseOptions) withSlot(ctx context.Context, sem chan struct{}, fn func()) {
	select {
	case <-ctx.Done():
		return
	case sem <- struct{}{}:
	}
	defer func() { <-sem }()
	fn()
}

func (opts *CascadeCloseOptions) withSlotErr(ctx context.Context, sem chan struct{}, fn func() error) error {
	select {
	case <-ctx.Done():
		return ctx.Err()
	case sem <- struct{}{}:
	}
	defer func() { <-sem }()
	return fn()
}

func (opts *CascadeCloseOptions) ensureMerged(ctx context.Context, client *apiClient, nd *node) (bool, error) {
	for i := range nd.prs {
		pr := &nd.prs[i]
		if pr.merged {
			continue
		}
		merged, err := client.prMerged(ctx, pr.number) // --graph mode: fetch merge state
		if err != nil {
			return false, err
		}
		pr.merged = merged
		if !merged {
			return false, nil
		}
	}
	return true, nil
}

// ───────────────────────── comments ─────────────────────────

func closeComment(g *graph, n int, orderIndex map[int]int, inScope map[int]bool, reasonText string) string {
	chain := closureExcluding(g, n, inScope)
	sort.Slice(chain, func(i, j int) bool { return orderIndex[chain[i]] < orderIndex[chain[j]] })
	chainStr := "(none)"
	if len(chain) > 0 {
		parts := make([]string, len(chain))
		for i, c := range chain {
			parts[i] = fmt.Sprintf("#%d", c)
		}
		chainStr = strings.Join(parts, ", ")
	}
	return fmt.Sprintf("✅ Closing as %s.\n\nResolved by %s.\nClosed after: %s",
		reasonText, resolvedByText(g.nodes[n].prs), chainStr)
}

func skipComment(blocker int) string {
	return fmt.Sprintf("⚠️ Skipped: blocked by #%d which did not close.", blocker)
}

func resolvedByText(prs []prRef) string {
	if len(prs) == 0 {
		return "no linked pull request"
	}
	nums := prNums(prs)
	parts := make([]string, len(nums))
	for i, n := range nums {
		parts[i] = fmt.Sprintf("#%d", n)
	}
	return strings.Join(parts, ", ")
}

// closureExcluding returns the transitive dependency closure of n (excluding n).
func closureExcluding(g *graph, n int, inScope map[int]bool) []int {
	out := map[int]bool{}
	var visit func(int)
	visit = func(x int) {
		for _, d := range g.nodes[x].deps {
			if !inScope[d] || out[d] {
				continue
			}
			out[d] = true
			visit(d)
		}
	}
	visit(n)
	res := make([]int, 0, len(out))
	for d := range out {
		res = append(res, d)
	}
	return res
}

// ───────────────────────── reporting ─────────────────────────

func (opts *CascadeCloseOptions) printPlan(g *graph, order []int, orderIndex map[int]int, inScope map[int]bool, reasonText string) {
	out := opts.IO.Out
	fmt.Fprintf(out, "Close order: %s\n\n", joinNums(order))
	for _, n := range order {
		fmt.Fprintf(out, "#%d\n%s\n\n", n, closeComment(g, n, orderIndex, inScope, reasonText))
	}
}

type jsonReport struct {
	Number     int     `json:"number"`
	Status     string  `json:"status"`
	Reason     *string `json:"reason"`
	DependsOn  []int   `json:"dependsOn"`
	ResolvedBy *int    `json:"resolvedBy"`
	Error      *string `json:"error"`
}

func (opts *CascadeCloseOptions) report(reports map[int]*report) error {
	nums := make([]int, 0, len(reports))
	for n := range reports {
		nums = append(nums, n)
	}
	sort.Ints(nums)

	var nClosed, nSkipped, nFailed int
	for _, n := range nums {
		switch reports[n].status {
		case statusClosed:
			nClosed++
		case statusSkipped:
			nSkipped++
		case statusFailed:
			nFailed++
		}
	}

	if opts.JSON {
		arr := make([]jsonReport, 0, len(nums))
		for _, n := range nums {
			r := reports[n]
			jr := jsonReport{Number: n, Status: string(r.status), DependsOn: ensureSlice(r.deps)}
			if r.status == statusClosed {
				reason := r.reason
				jr.Reason = &reason
			}
			if len(r.prs) > 0 {
				pr := r.prs[0]
				jr.ResolvedBy = &pr
			}
			if r.err != "" {
				e := r.err
				jr.Error = &e
			}
			arr = append(arr, jr)
		}
		enc := json.NewEncoder(opts.IO.Out)
		enc.SetIndent("", "  ")
		if err := enc.Encode(arr); err != nil {
			return err
		}
	} else {
		out := opts.IO.Out
		for _, n := range nums {
			r := reports[n]
			line := fmt.Sprintf("#%d %s", n, r.status)
			if r.err != "" {
				line += " (" + r.err + ")"
			}
			fmt.Fprintln(out, line)
		}
		fmt.Fprintf(out, "\n%d closed, %d skipped, %d failed\n", nClosed, nSkipped, nFailed)
	}

	if nFailed > 0 || nSkipped > 0 {
		return cmdutil.SilentError
	}
	return nil
}

// ───────────────────────── api client ─────────────────────────

type apiClient struct {
	gql  *api.Client
	repo ghrepo.Interface
}

type discovered struct {
	deps []int
	prs  []prRef
}

const discoverQuery = `query CascadeGraph($owner: String!, $repo: String!, $number: Int!) {
  repository(owner: $owner, name: $repo) {
    issue(number: $number) {
      number
      state
      subIssues(first: 100) { nodes { number } }
      blockedBy(first: 100) { nodes { number } }
      closedByPullRequestsReferences(first: 100) { nodes { number state merged } }
    }
  }
}`

func (c *apiClient) discover(ctx context.Context, number int) (discovered, error) {
	var resp struct {
		Repository struct {
			Issue struct {
				Number    int
				State     string
				SubIssues struct {
					Nodes []struct{ Number int }
				} `json:"subIssues"`
				BlockedBy struct {
					Nodes []struct{ Number int }
				} `json:"blockedBy"`
				ClosedByPullRequestsReferences struct {
					Nodes []struct {
						Number int
						State  string
						Merged bool
					}
				} `json:"closedByPullRequestsReferences"`
			}
		}
	}
	vars := map[string]interface{}{
		"owner":  c.repo.RepoOwner(),
		"repo":   c.repo.RepoName(),
		"number": number,
	}
	if err := c.gql.GraphQL(c.repo.RepoHost(), discoverQuery, vars, &resp); err != nil {
		return discovered{}, err
	}
	var d discovered
	for _, s := range resp.Repository.Issue.SubIssues.Nodes {
		d.deps = append(d.deps, s.Number)
	}
	for _, b := range resp.Repository.Issue.BlockedBy.Nodes {
		d.deps = append(d.deps, b.Number)
	}
	for _, p := range resp.Repository.Issue.ClosedByPullRequestsReferences.Nodes {
		d.prs = append(d.prs, prRef{number: p.Number, merged: p.Merged})
	}
	return d, nil
}

const commentMutation = `mutation CascadeComment($input: AddCommentInput!) {
  addComment(input: $input) { clientMutationId }
}`

func (c *apiClient) comment(ctx context.Context, number int, body string, opts *CascadeCloseOptions) error {
	return withRetry(ctx, opts, func() error {
		var resp struct {
			AddComment struct{ ClientMutationID string }
		}
		vars := map[string]interface{}{
			"input": map[string]interface{}{"issueNumber": number, "body": body},
		}
		return c.gql.GraphQL(c.repo.RepoHost(), commentMutation, vars, &resp)
	})
}

const closeMutation = `mutation CascadeClose($input: CloseIssueInput!) {
  closeIssue(input: $input) { issue { number } }
}`

func (c *apiClient) closeIssue(ctx context.Context, number int, stateReason string, opts *CascadeCloseOptions) error {
	return withRetry(ctx, opts, func() error {
		var resp struct {
			CloseIssue struct {
				Issue struct{ Number int }
			}
		}
		vars := map[string]interface{}{
			"input": map[string]interface{}{"issueNumber": number, "stateReason": stateReason},
		}
		return c.gql.GraphQL(c.repo.RepoHost(), closeMutation, vars, &resp)
	})
}

const prStateQuery = `query CascadePRState($owner: String!, $repo: String!, $number: Int!) {
  repository(owner: $owner, name: $repo) {
    pullRequest(number: $number) { number merged }
  }
}`

func (c *apiClient) prMerged(ctx context.Context, number int) (bool, error) {
	var resp struct {
		Repository struct {
			PullRequest struct {
				Number int
				Merged bool
			} `json:"pullRequest"`
		}
	}
	vars := map[string]interface{}{
		"owner":  c.repo.RepoOwner(),
		"repo":   c.repo.RepoName(),
		"number": number,
	}
	if err := c.gql.GraphQL(c.repo.RepoHost(), prStateQuery, vars, &resp); err != nil {
		return false, err
	}
	return resp.Repository.PullRequest.Merged, nil
}

// withRetry runs fn, retrying with exponential backoff on rate-limit responses.
func withRetry(ctx context.Context, opts *CascadeCloseOptions, fn func() error) error {
	var err error
	for attempt := 0; attempt < opts.maxAttempts; attempt++ {
		if attempt > 0 {
			if e := opts.sleep(ctx, opts.backoffBase<<(attempt-1)); e != nil {
				return e
			}
		}
		err = fn()
		if err == nil {
			return nil
		}
		if !isRateLimited(err) {
			return err
		}
	}
	return err
}

func isRateLimited(err error) bool {
	var httpErr api.HTTPError
	if errors.As(err, &httpErr) {
		return httpErr.StatusCode == 429 || httpErr.StatusCode == 403
	}
	return false
}

func sleepCtx(ctx context.Context, d time.Duration) error {
	t := time.NewTimer(d)
	defer t.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-t.C:
		return nil
	}
}

// ───────────────────────── small helpers ─────────────────────────

func prNums(prs []prRef) []int {
	out := make([]int, len(prs))
	for i, p := range prs {
		out[i] = p.number
	}
	sort.Ints(out)
	return out
}

func sortedUnique(in []int) []int {
	if len(in) == 0 {
		return nil
	}
	seen := map[int]bool{}
	out := make([]int, 0, len(in))
	for _, v := range in {
		if !seen[v] {
			seen[v] = true
			out = append(out, v)
		}
	}
	sort.Ints(out)
	return out
}

func contains(s []int, v int) bool {
	for _, x := range s {
		if x == v {
			return true
		}
	}
	return false
}

func insertSorted(s []int, v int) []int {
	i := sort.SearchInts(s, v)
	s = append(s, 0)
	copy(s[i+1:], s[i:])
	s[i] = v
	return s
}

func joinNums(ns []int) string {
	parts := make([]string, len(ns))
	for i, n := range ns {
		parts[i] = fmt.Sprintf("#%d", n)
	}
	return strings.Join(parts, ", ")
}

func ensureSlice(s []int) []int {
	if s == nil {
		return []int{}
	}
	return s
}
