// This native JSONL fixture exercises the real subprocess scheduler on every
// host. A gate controls completion order without relying on relative sleeps.
package main

import (
	"bufio"
	"encoding/json"
	"fmt"
	"os"
	"time"
)

type request struct {
	RequestID     string `json:"request_id"`
	WaitFor       string `json:"wait_for"`
	WaitTimeoutMS int    `json:"wait_timeout_ms"`
	Release       string `json:"release"`
}

func waitForGate(path string, timeoutMS int) error {
	if timeoutMS <= 0 {
		return fmt.Errorf("gate timeout must be positive")
	}
	ticker := time.NewTicker(time.Millisecond)
	defer ticker.Stop()
	timeout := time.NewTimer(time.Duration(timeoutMS) * time.Millisecond)
	defer timeout.Stop()
	for {
		if _, err := os.Stat(path); err == nil {
			return nil
		} else if !os.IsNotExist(err) {
			return err
		}
		select {
		case <-timeout.C:
			return fmt.Errorf("timed out waiting for gate %q", path)
		case <-ticker.C:
		}
	}
}

func run() error {
	scanner := bufio.NewScanner(os.Stdin)
	output, progress := json.NewEncoder(os.Stdout), json.NewEncoder(os.Stderr)
	for batchIndex := 1; scanner.Scan(); batchIndex++ {
		var r request
		if err := json.Unmarshal(scanner.Bytes(), &r); err != nil {
			return err
		}
		if err := progress.Encode(map[string]any{
			"event": "request_started", "request_id": r.RequestID, "batch_index": batchIndex,
		}); err != nil {
			return err
		}
		if r.WaitFor != "" {
			if err := waitForGate(r.WaitFor, r.WaitTimeoutMS); err != nil {
				return err
			}
		}
		if r.Release != "" {
			if err := os.WriteFile(r.Release, nil, 0o600); err != nil {
				return err
			}
		}
		if err := output.Encode(map[string]any{
			"request_id": r.RequestID, "result": map[string]any{"completed": true},
		}); err != nil {
			return err
		}
	}
	return scanner.Err()
}

func main() {
	if err := run(); err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(1)
	}
}
